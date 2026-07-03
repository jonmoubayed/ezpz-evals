"""Triage engine: mine a finished run's stored scores for suspected eval vs pipeline problems.

All signals are deterministic (no LLM, no network). The output is a ranked queue where each
item has a kind, a rank (impact estimate), the affected (doc, field, pipelines), compact
evidence rows, and a suggested fix.

Signal summary
--------------
consensus_vs_gt        ≥2 pipelines agree on a value ≠ GT, and they outnumber disagreers
hallucination_on_absent GT is ABSENT, ≥2 pipelines predict the same non-null value
near_miss              failing cell where predicted ≈ GT (case/punct/seq-ratio/numeric)
systematic_field       field micro-accuracy < 0.5 across ALL pipelines (≥3 labeled docs)
single_outlier         exactly 1 pipeline fails a cell where ≥2 others pass
error_bucket           errored results clustered by error_class per pipeline
normalizer_suspect     canonical forms differ but string reps match after lowercase/strip

Item shape (stable — later milestones consume this)
---------------------------------------------------
{
  "id": str,           # sha256 hex[:12] of f"{run_id}|{kind}|{doc_id}|{field}|{sorted pids}"
  "kind": str,
  "rank": float,       # affected_fieldscore_count * kind_weight
  "affected": {"doc_id": str | None, "field": str | None, "pipeline_ids": [str]},
  "evidence": [ {"pipeline_id": str, "gt_state": "present"|"absent"|"not_labeled", ...} ],
  "suggested": {"fix_type": str, "target": {...}, "patch": {...}} | None,
  "informational": True,   # OPTIONAL top-level key — present (True) ONLY on advisory
                           # kinds with no actionable fix (currently normalizer_suspect,
                           # whose "suggested" is None); absent on every other kind.
                           # Consumers must use item.get("informational").
}
Every evidence row carries an explicit "gt_state" except error_bucket rows, which
describe whole-result errors (no field-level GT applies).

Invariants
----------
- Reads ONLY canonical stored shapes (FieldScore, ExtractionResult.fields, GT dicts).
- Never branches on adapter/tool name; pipelines identified by config_hash only.
- Three GT states preserved: present-value, ABSENT sentinel, not-labeled (key absent).
- De-dupe: for a given (doc_id, field) cell, only the highest-weight kind appears.
- Determinism: same inputs → identical ids, order, and content.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from collections import defaultdict
from decimal import Decimal
from typing import Any

from ezpz.core.document import ABSENT
from ezpz.core.result import ExtractionResult, ResultStatus
from ezpz.core.score import FieldScore
from ezpz.core.task import Task
from ezpz.core.values import UNPARSEABLE, CurrencyValue, ValueType
from ezpz.normalize.canonical import normalize_value
from ezpz.store.sqlite import SqliteStore

# ---------------------------------------------------------------------------
# Kind weights — named constants used for ranking and de-duplication
# ---------------------------------------------------------------------------
WEIGHT_CONSENSUS_VS_GT = 3.0
WEIGHT_HALLUCINATION_ON_ABSENT = 2.5
WEIGHT_NEAR_MISS = 2.0
WEIGHT_SYSTEMATIC_FIELD = 1.5
WEIGHT_ERROR_BUCKET = 1.2
WEIGHT_SINGLE_OUTLIER = 1.0
WEIGHT_NORMALIZER_SUSPECT = 0.5

_KIND_WEIGHTS: dict[str, float] = {
    "consensus_vs_gt": WEIGHT_CONSENSUS_VS_GT,
    "hallucination_on_absent": WEIGHT_HALLUCINATION_ON_ABSENT,
    "near_miss": WEIGHT_NEAR_MISS,
    "systematic_field": WEIGHT_SYSTEMATIC_FIELD,
    "error_bucket": WEIGHT_ERROR_BUCKET,
    "single_outlier": WEIGHT_SINGLE_OUTLIER,
    "normalizer_suspect": WEIGHT_NORMALIZER_SUSPECT,
}

# Thresholds
_SYSTEMATIC_MIN_DOCS = 3  # minimum labeled docs to fire systematic_field
_NEAR_MISS_SEQ_RATIO = 0.9  # difflib ratio threshold for string near-misses
_NEAR_MISS_NUMERIC_REL = 0.01  # 1% relative tolerance for numeric near-misses

_PUNCT_RE = re.compile(r"[^\w\s]")  # characters to strip when checking punct-only diffs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def triage_queue(store: SqliteStore, run_id: str, limit: int = 50) -> list[dict]:
    """Return a ranked list of suspected eval or pipeline problems for run_id.

    Loads the run's results, scores, and ground truth once; runs all signal detectors
    over the in-memory data; de-duplicates to one item per (doc, field) cell; sorts by
    rank descending (ties broken by id for determinism); truncates to limit.
    """
    run = store.load_run(run_id)
    task = store.load_task(run.task_ref)
    scores = store.load_scores(run_id)
    results = store.load_results(run_id)

    doc_ids = sorted({s.doc_id for s in scores} | {r.doc_id for r in results})
    if not doc_ids:
        return []

    # Ground truth per doc (raw as stored; may be None for unlabeled docs)
    gt_cache: dict[str, dict | None] = {
        doc_id: store.load_ground_truth(run_id, doc_id) for doc_id in doc_ids
    }

    pipeline_ids = [pc.config_hash for pc in run.pipelines]
    spec_by_name = {f.name: f for f in task.fields}

    # Index: scores per (doc_id, field, pipeline_id)
    scores_by_cell: dict[tuple[str, str, str], list[FieldScore]] = defaultdict(list)
    for s in scores:
        scores_by_cell[(s.doc_id, s.field, s.pipeline_id)].append(s)

    # Build re-normalised prediction index: (doc_id, pipeline_id, field_name) → canonical value.
    # The SQLite store serialises typed canonical values (e.g. CurrencyValue) as plain JSON
    # dicts; on load they come back as dicts.  Re-applying normalize_value restores the
    # canonical Python type so equality checks against freshly-normalised GT are consistent.
    # This is idempotent for types already stored as native scalars (str/int/bool/None).
    norm_pred: dict[tuple[str, str, str], Any] = {}
    for r in results:
        for field_name, fv in r.fields.items():
            spec = spec_by_name.get(field_name)
            if spec is not None:
                norm_pred[(r.doc_id, r.pipeline_id, field_name)] = normalize_value(
                    fv.value, spec
                )

    # Run all signal detectors
    all_items: list[dict] = []
    all_items.extend(
        _signal_consensus_vs_gt(
            run_id, task, doc_ids, gt_cache, pipeline_ids, norm_pred, scores_by_cell
        )
    )
    all_items.extend(
        _signal_hallucination_on_absent(
            run_id, task, doc_ids, gt_cache, pipeline_ids, norm_pred, scores_by_cell
        )
    )
    all_items.extend(
        _signal_near_miss(
            run_id, task, doc_ids, gt_cache, pipeline_ids, norm_pred, scores_by_cell
        )
    )
    all_items.extend(
        _signal_systematic_field(
            run_id, task, doc_ids, gt_cache, pipeline_ids, scores_by_cell
        )
    )
    all_items.extend(
        _signal_single_outlier(
            run_id, task, doc_ids, gt_cache, pipeline_ids, scores_by_cell
        )
    )
    all_items.extend(_signal_error_bucket(run_id, results, pipeline_ids))
    all_items.extend(
        _signal_normalizer_suspect(
            run_id, task, doc_ids, gt_cache, pipeline_ids, norm_pred, scores_by_cell
        )
    )

    # De-dupe: for a given (doc_id, field) where both are not-None, keep the highest-
    # weight kind only. Items where doc_id or field is None (systematic_field, error_bucket)
    # represent different dimensions and are kept as-is.
    dedup: dict[tuple[str, str], dict] = {}
    standalone: list[dict] = []
    for item in all_items:
        doc = item["affected"]["doc_id"]
        field = item["affected"]["field"]
        if doc is not None and field is not None:
            key = (doc, field)
            cur = dedup.get(key)
            new_w = _kind_weight(item["kind"])
            if cur is None:
                dedup[key] = item
            elif new_w > _kind_weight(cur["kind"]):
                dedup[key] = item
            elif new_w == _kind_weight(cur["kind"]) and item["id"] < cur["id"]:
                dedup[key] = item  # tie-break by id for determinism
        else:
            standalone.append(item)

    merged = list(dedup.values()) + standalone
    merged.sort(key=lambda x: (-x["rank"], x["id"]))
    return merged[:limit]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _item_id(
    run_id: str,
    kind: str,
    doc_id: str | None,
    field: str | None,
    pipeline_ids: list[str],
) -> str:
    """Stable 12-char hex id: sha256 of the item's identity tuple."""
    key = f"{run_id}|{kind}|{doc_id}|{field}|{','.join(sorted(pipeline_ids))}"
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def _kind_weight(kind: str) -> float:
    return _KIND_WEIGHTS.get(kind, 0.0)


def _display(value: Any) -> str:
    """Human-readable canonical value for evidence rows."""
    if value is None:
        return "null"
    if value is UNPARSEABLE or (isinstance(value, str) and value == "__UNPARSEABLE__"):
        return "UNPARSEABLE"
    if value == ABSENT:
        return "ABSENT"
    if isinstance(value, CurrencyValue):
        return f"{value.amount} {value.currency or ''}".strip()
    if isinstance(value, list):
        return f"[{len(value)} items]"
    if isinstance(value, dict):
        return str(value)[:80]
    return str(value)


def _jsonable(value: Any) -> Any:
    """Convert a canonical Python value to its JSON-serializable disk form.

    This is the inverse of normalize_value: produces the same representation
    that would appear in a GT file so that _matches_before's equality check
    passes when comparing against disk state.

    CurrencyValue → {"amount": str(amount), "currency": currency} — matching the
    string-amount format used in GT JSON files (Decimal stored as str).
    Lists and dicts are processed recursively.
    Scalar types (str, int, float, bool, None) pass through unchanged.
    """
    if value is None:
        return None
    if isinstance(value, CurrencyValue):
        return {
            "amount": str(value.amount) if value.amount is not None else None,
            "currency": value.currency,
        }
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    # Decimal (e.g. from numeric fields stored as Decimal by normalize_value)
    try:
        from decimal import Decimal
        if isinstance(value, Decimal):
            return float(value)
    except ImportError:
        pass
    return value


def _gt_state(raw_gt: dict | None, field_name: str) -> tuple[str, Any]:
    """Return (state, raw_value) for this field's ground truth.

    States: "present" | "absent" | "not_labeled".
    """
    if raw_gt is None or field_name not in raw_gt:
        return "not_labeled", None
    v = raw_gt[field_name]
    if v == ABSENT:
        return "absent", None
    return "present", v


def _pred_value(norm_pred: dict, doc_id: str, pipeline_id: str, field_name: str) -> Any:
    """Re-normalised canonical predicted value from the pre-built norm_pred index.

    norm_pred is keyed by (doc_id, pipeline_id, field_name) and holds values that have
    been passed through normalize_value after loading from the store, so complex types
    (CurrencyValue serialised as dict) are restored to their canonical Python types.
    """
    return norm_pred.get((doc_id, pipeline_id, field_name))


def _cell_score_count(
    doc_id: str, field: str, pids: list[str], scores_by_cell: dict
) -> int:
    """Number of FieldScores for the given (doc, field, pipeline) cells."""
    total = sum(len(scores_by_cell.get((doc_id, field, pid), [])) for pid in pids)
    return max(1, total)


def _is_near_miss(pred: Any, canonical_gt: Any, field_type: ValueType) -> bool:
    """True if a failing cell's predicted value is very close to the GT."""
    if pred is None or canonical_gt is None:
        return False
    if pred is UNPARSEABLE or canonical_gt is UNPARSEABLE:
        return False
    if pred == canonical_gt:
        return False  # already passing; not a near-miss in the failing sense

    if field_type in (
        ValueType.STRING,
        ValueType.ENUM,
        ValueType.DATE,
        ValueType.DATETIME,
    ):
        a, b = str(pred), str(canonical_gt)
        # Case + whitespace
        if a.lower().strip() == b.lower().strip():
            return True
        # Punctuation-stripped case

        def _clean(s: str) -> str:
            return _PUNCT_RE.sub("", s.lower()).strip()

        if _clean(a) == _clean(b):
            return True
        # SequenceMatcher similarity
        if (
            difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
            >= _NEAR_MISS_SEQ_RATIO
        ):
            return True

    if field_type in (ValueType.NUMBER, ValueType.INTEGER):
        try:
            a_f = float(Decimal(str(pred)))
            b_f = float(Decimal(str(canonical_gt)))
            denom = abs(b_f) if abs(b_f) > 1e-12 else 1e-12
            if abs(a_f - b_f) / denom <= _NEAR_MISS_NUMERIC_REL:
                return True
        except Exception:
            pass

    if field_type == ValueType.CURRENCY:
        if isinstance(pred, CurrencyValue) and isinstance(canonical_gt, CurrencyValue):
            try:
                a_f = float(pred.amount)
                b_f = float(canonical_gt.amount)
                denom = abs(b_f) if abs(b_f) > 1e-12 else 1e-12
                if abs(a_f - b_f) / denom <= _NEAR_MISS_NUMERIC_REL:
                    return True
            except Exception:
                pass

    return False


def _is_normalizer_suspect(pred: Any, canonical_gt: Any) -> bool:
    """True if canonical forms differ but their string representations match after
    trivial lowercase + strip — meaning the normalizer missed an equivalence."""
    if pred is None or canonical_gt is None:
        return False
    if pred is UNPARSEABLE or canonical_gt is UNPARSEABLE:
        return False
    if pred == canonical_gt:
        return False
    return str(pred).lower().strip() == str(canonical_gt).lower().strip()


# ---------------------------------------------------------------------------
# Signal detectors — each returns a list[dict] of raw items
# ---------------------------------------------------------------------------


def _signal_consensus_vs_gt(
    run_id: str,
    task: Task,
    doc_ids: list[str],
    gt_cache: dict,
    pipeline_ids: list[str],
    norm_pred: dict,
    scores_by_cell: dict,
) -> list[dict]:
    """Labeled field where ≥2 pipelines agree on the same wrong value, outnumbering the rest."""
    items: list[dict] = []
    for doc_id in doc_ids:
        for field in task.fields:
            state, raw_val = _gt_state(gt_cache.get(doc_id), field.name)
            if state != "present":
                continue
            canonical_gt = normalize_value(raw_val, field)

            # Collect each pipeline's canonical predicted value — ONLY pipelines that
            # actually produced a prediction for this field.  Errored results store no
            # fields, so they have no norm_pred entry; including them would let ≥2
            # errored pipelines form a fake `None` consensus and propose nulling GT
            # (mirrors the non-prediction guard in _signal_hallucination_on_absent).
            preds: dict[str, Any] = {
                pid: norm_pred[(doc_id, pid, field.name)]
                for pid in pipeline_ids
                if (doc_id, pid, field.name) in norm_pred
            }

            # Group pipelines that predict something other than the GT
            wrong_by_repr: dict[str, list[str]] = defaultdict(list)
            for pid, pred in preds.items():
                if pred != canonical_gt:
                    wrong_by_repr[repr(pred)].append(pid)

            if not wrong_by_repr:
                continue

            # Find the most common wrong value
            best_pids = max(wrong_by_repr.values(), key=len)
            n_agree = len(best_pids)
            n_total = len(preds)
            n_disagree = n_total - n_agree

            if n_agree < 2 or n_agree < n_disagree:
                continue

            consensus_pred = preds[best_pids[0]]
            evidence = [
                {
                    "pipeline_id": pid,
                    "predicted": _display(preds[pid]),
                    "expected": _display(canonical_gt),
                    "gt_state": "present",
                    "passed": preds[pid] == canonical_gt,
                }
                for pid in pipeline_ids
                if pid in preds
            ]
            count = _cell_score_count(doc_id, field.name, best_pids, scores_by_cell)
            item_id = _item_id(run_id, "consensus_vs_gt", doc_id, field.name, best_pids)
            # Build the proposed GtState: null consensus means the value is likely absent
            if consensus_pred is None:
                proposed_patch = {"state": "absent"}
            else:
                proposed_patch = {"state": "present", "value": _jsonable(consensus_pred)}
            items.append(
                {
                    "id": item_id,
                    "kind": "consensus_vs_gt",
                    "rank": count * WEIGHT_CONSENSUS_VS_GT,
                    "affected": {
                        "doc_id": doc_id,
                        "field": field.name,
                        "pipeline_ids": sorted(best_pids),
                    },
                    "evidence": evidence,
                    "suggested": {
                        "fix_type": "gt_correction",
                        "target": {"doc_id": doc_id, "field": field.name},
                        "patch": {
                            "current": {
                                "state": "present",
                                "value": _jsonable(canonical_gt),
                            },
                            "proposed": proposed_patch,
                        },
                    },
                }
            )
    return items


def _signal_hallucination_on_absent(
    run_id: str,
    task: Task,
    doc_ids: list[str],
    gt_cache: dict,
    pipeline_ids: list[str],
    norm_pred: dict,
    scores_by_cell: dict,
) -> list[dict]:
    """GT is ABSENT for the field, and ≥2 pipelines hallucinate the same value."""
    items: list[dict] = []
    for doc_id in doc_ids:
        for field in task.fields:
            state, _ = _gt_state(gt_cache.get(doc_id), field.name)
            if state != "absent":
                continue

            # Collect hallucinated values per pipeline (non-null, non-ABSENT predictions)
            hall_by_repr: dict[str, list[str]] = defaultdict(list)
            for pid in pipeline_ids:
                pred = _pred_value(norm_pred, doc_id, pid, field.name)
                if pred is not None and pred != ABSENT and pred is not UNPARSEABLE:
                    hall_by_repr[repr(pred)].append(pid)

            if not hall_by_repr:
                continue

            # Find group with ≥2 agreeing hallucinations
            best_pids = max(hall_by_repr.values(), key=len)
            if len(best_pids) < 2:
                continue

            consensus_hall = _pred_value(norm_pred, doc_id, best_pids[0], field.name)
            evidence = [
                {
                    "pipeline_id": pid,
                    "predicted": _display(
                        _pred_value(norm_pred, doc_id, pid, field.name)
                    ),
                    "expected": "ABSENT",
                    "gt_state": "absent",
                    "passed": False,
                }
                for pid in pipeline_ids
            ]
            count = _cell_score_count(doc_id, field.name, best_pids, scores_by_cell)
            item_id = _item_id(
                run_id, "hallucination_on_absent", doc_id, field.name, best_pids
            )
            items.append(
                {
                    "id": item_id,
                    "kind": "hallucination_on_absent",
                    "rank": count * WEIGHT_HALLUCINATION_ON_ABSENT,
                    "affected": {
                        "doc_id": doc_id,
                        "field": field.name,
                        "pipeline_ids": sorted(best_pids),
                    },
                    "evidence": evidence,
                    "suggested": {
                        "fix_type": "gt_correction",
                        "target": {"doc_id": doc_id, "field": field.name},
                        "patch": {
                            "current": {"state": "absent"},
                            "proposed": {
                                "state": "present",
                                "value": _jsonable(consensus_hall),
                            },
                        },
                    },
                }
            )
    return items


def _signal_near_miss(
    run_id: str,
    task: Task,
    doc_ids: list[str],
    gt_cache: dict,
    pipeline_ids: list[str],
    norm_pred: dict,
    scores_by_cell: dict,
) -> list[dict]:
    """Failing cells where predicted ≈ GT (case/punct/seq-ratio/numeric tolerance)."""
    items: list[dict] = []
    for doc_id in doc_ids:
        for field in task.fields:
            state, raw_val = _gt_state(gt_cache.get(doc_id), field.name)
            if state != "present":
                continue
            canonical_gt = normalize_value(raw_val, field)

            near_miss_pids: list[str] = []
            for pid in pipeline_ids:
                cell_scores = scores_by_cell.get((doc_id, field.name, pid), [])
                if not cell_scores:
                    continue
                if all(s.passed for s in cell_scores):
                    continue  # passing — not a near-miss issue
                pred = _pred_value(norm_pred, doc_id, pid, field.name)
                if _is_near_miss(pred, canonical_gt, field.type):
                    near_miss_pids.append(pid)

            if not near_miss_pids:
                continue

            evidence = [
                {
                    "pipeline_id": pid,
                    "predicted": _display(
                        _pred_value(norm_pred, doc_id, pid, field.name)
                    ),
                    "expected": _display(canonical_gt),
                    "gt_state": "present",
                    "passed": False,
                    "near_miss": True,
                }
                for pid in near_miss_pids
            ]
            count = _cell_score_count(
                doc_id, field.name, near_miss_pids, scores_by_cell
            )
            item_id = _item_id(run_id, "near_miss", doc_id, field.name, near_miss_pids)
            items.append(
                {
                    "id": item_id,
                    "kind": "near_miss",
                    "rank": count * WEIGHT_NEAR_MISS,
                    "affected": {
                        "doc_id": doc_id,
                        "field": field.name,
                        "pipeline_ids": sorted(near_miss_pids),
                    },
                    "evidence": evidence,
                    "suggested": {
                        "fix_type": "scorer_config",
                        "target": {"field": field.name},
                        "patch": {
                            "note": "scoring may be over-strict; predicted is very close to GT",
                        },
                    },
                }
            )
    return items


def _signal_systematic_field(
    run_id: str,
    task: Task,
    doc_ids: list[str],
    gt_cache: dict,
    pipeline_ids: list[str],
    scores_by_cell: dict,
) -> list[dict]:
    """Field micro-accuracy < 0.5 across ALL pipelines with ≥3 labeled docs."""
    items: list[dict] = []
    for field in task.fields:
        labeled_docs = [
            d
            for d in doc_ids
            if _gt_state(gt_cache.get(d), field.name)[0] in ("present", "absent")
        ]
        if len(labeled_docs) < _SYSTEMATIC_MIN_DOCS:
            continue

        # Every pipeline with scored cells must be below 0.5
        all_below = True
        any_scored = False
        for pid in pipeline_ids:
            passes: list[float] = [
                1.0 if s.passed else 0.0
                for d in labeled_docs
                for s in scores_by_cell.get((d, field.name, pid), [])
            ]
            if not passes:
                continue  # no scored cells for this pipeline — skip
            any_scored = True
            if sum(passes) / len(passes) >= 0.5:
                all_below = False
                break

        if not all_below or not any_scored:
            continue

        fail_count = sum(
            1
            for pid in pipeline_ids
            for d in labeled_docs
            for s in scores_by_cell.get((d, field.name, pid), [])
            if not s.passed
        )
        # Per-(pipeline, doc) rows so every row carries an explicit single gt_state
        # ("present" | "absent"; not_labeled docs are excluded from labeled_docs).
        # Capped at 5 docs per pipeline to keep items compact (mirrors error_bucket).
        evidence = []
        for pid in pipeline_ids:
            passes = [
                1.0 if s.passed else 0.0
                for d in labeled_docs
                for s in scores_by_cell.get((d, field.name, pid), [])
            ]
            if not passes:
                continue  # no scored cells for this pipeline — nothing to evidence
            accuracy = round(sum(passes) / len(passes), 4)
            for d in labeled_docs[:5]:
                cell_scores = scores_by_cell.get((d, field.name, pid), [])
                if not cell_scores:
                    continue
                evidence.append(
                    {
                        "pipeline_id": pid,
                        "field": field.name,
                        "doc_id": d,
                        "gt_state": _gt_state(gt_cache.get(d), field.name)[0],
                        "passed": all(s.passed for s in cell_scores),
                        "accuracy": accuracy,
                        "labeled_docs": len(labeled_docs),
                    }
                )

        item_id = _item_id(run_id, "systematic_field", None, field.name, pipeline_ids)
        items.append(
            {
                "id": item_id,
                "kind": "systematic_field",
                "rank": max(1, fail_count) * WEIGHT_SYSTEMATIC_FIELD,
                "affected": {
                    "doc_id": None,
                    "field": field.name,
                    "pipeline_ids": sorted(pipeline_ids),
                },
                "evidence": evidence,
                "suggested": {
                    "fix_type": "field_description",
                    "target": {"field": field.name},
                    "patch": {
                        "note": (
                            f"micro accuracy < 0.5 across all pipelines "
                            f"on {len(labeled_docs)} labeled docs"
                        ),
                    },
                },
            }
        )
    return items


def _signal_single_outlier(
    run_id: str,
    task: Task,
    doc_ids: list[str],
    gt_cache: dict,
    pipeline_ids: list[str],
    scores_by_cell: dict,
) -> list[dict]:
    """Exactly one pipeline fails a (doc, field) cell where ≥2 others pass."""
    items: list[dict] = []
    for doc_id in doc_ids:
        for field in task.fields:
            state, _ = _gt_state(gt_cache.get(doc_id), field.name)
            if state == "not_labeled":
                continue  # only operate on labeled cells

            failing: list[str] = []
            passing: list[str] = []
            for pid in pipeline_ids:
                cell_scores = scores_by_cell.get((doc_id, field.name, pid), [])
                if not cell_scores:
                    continue  # no scores → skip (not in the denominator)
                if any(not s.passed for s in cell_scores):
                    failing.append(pid)
                else:
                    passing.append(pid)

            if len(failing) != 1 or len(passing) < 2:
                continue

            outlier_pid = failing[0]
            count = _cell_score_count(doc_id, field.name, failing, scores_by_cell)
            item_id = _item_id(run_id, "single_outlier", doc_id, field.name, failing)
            evidence = [
                {
                    "pipeline_id": pid,
                    "gt_state": state,
                    "passed": pid in passing,
                    "is_outlier": pid == outlier_pid,
                }
                for pid in pipeline_ids
                if scores_by_cell.get((doc_id, field.name, pid))
            ]
            items.append(
                {
                    "id": item_id,
                    "kind": "single_outlier",
                    "rank": count * WEIGHT_SINGLE_OUTLIER,
                    "affected": {
                        "doc_id": doc_id,
                        "field": field.name,
                        "pipeline_ids": [outlier_pid],
                    },
                    "evidence": evidence,
                    "suggested": {
                        "fix_type": "pipeline_prompt",
                        "target": {
                            "pipeline_id": outlier_pid,
                            "doc_id": doc_id,
                            "field": field.name,
                        },
                        "patch": {
                            "note": "this pipeline is the only one failing this cell"
                        },
                    },
                }
            )
    return items


def _signal_error_bucket(
    run_id: str,
    results: list[ExtractionResult],
    pipeline_ids: list[str],
) -> list[dict]:
    """Errored results clustered by (pipeline_id, error_class); parse/refusal highlighted."""
    items: list[dict] = []
    # Group by (pipeline_id, error_class)
    clusters: dict[tuple[str, str], list[ExtractionResult]] = defaultdict(list)
    for r in results:
        if r.status is ResultStatus.ERROR:
            ec = (r.error.error_class if r.error else None) or "unknown"
            clusters[(r.pipeline_id, ec)].append(r)

    for (pid, ec), cluster in sorted(clusters.items()):
        # Use error_class as a discriminator in the key to keep item IDs unique per cluster
        item_id = _item_id(run_id, "error_bucket", None, ec, [pid])
        fix_type = (
            "pipeline_prompt" if ec in ("parse", "refusal") else "task_instructions"
        )
        evidence = [
            {
                "pipeline_id": pid,
                "doc_id": r.doc_id,
                "error_class": ec,
                "message": ((r.error.message or "") if r.error else "")[:200],
            }
            for r in cluster[:5]  # cap evidence at 5 rows to keep items compact
        ]
        items.append(
            {
                "id": item_id,
                "kind": "error_bucket",
                "rank": len(cluster) * WEIGHT_ERROR_BUCKET,
                "affected": {"doc_id": None, "field": None, "pipeline_ids": [pid]},
                "evidence": evidence,
                "suggested": {
                    "fix_type": fix_type,
                    "target": {"pipeline_id": pid, "error_class": ec},
                    "patch": {"error_class": ec, "count": len(cluster)},
                },
            }
        )
    return items


def _signal_normalizer_suspect(
    run_id: str,
    task: Task,
    doc_ids: list[str],
    gt_cache: dict,
    pipeline_ids: list[str],
    norm_pred: dict,
    scores_by_cell: dict,
) -> list[dict]:
    """Failing cells where canonical forms differ but str reps match after lowercase/strip.

    Informational — no fix_type; suggests the central normalizer missed an equivalence.
    """
    items: list[dict] = []
    for doc_id in doc_ids:
        for field in task.fields:
            state, raw_val = _gt_state(gt_cache.get(doc_id), field.name)
            if state != "present":
                continue
            canonical_gt = normalize_value(raw_val, field)

            suspect_pids: list[str] = []
            for pid in pipeline_ids:
                cell_scores = scores_by_cell.get((doc_id, field.name, pid), [])
                if not cell_scores or all(s.passed for s in cell_scores):
                    continue
                pred = _pred_value(norm_pred, doc_id, pid, field.name)
                if _is_normalizer_suspect(pred, canonical_gt):
                    suspect_pids.append(pid)

            if not suspect_pids:
                continue

            evidence = [
                {
                    "pipeline_id": pid,
                    "predicted": _display(
                        _pred_value(norm_pred, doc_id, pid, field.name)
                    ),
                    "expected": _display(canonical_gt),
                    "gt_state": "present",
                    "predicted_lower": str(
                        _pred_value(norm_pred, doc_id, pid, field.name)
                    )
                    .lower()
                    .strip(),
                    "expected_lower": str(canonical_gt).lower().strip(),
                }
                for pid in suspect_pids
            ]
            count = _cell_score_count(doc_id, field.name, suspect_pids, scores_by_cell)
            item_id = _item_id(
                run_id, "normalizer_suspect", doc_id, field.name, suspect_pids
            )
            items.append(
                {
                    "id": item_id,
                    "kind": "normalizer_suspect",
                    "rank": count * WEIGHT_NORMALIZER_SUSPECT,
                    "affected": {
                        "doc_id": doc_id,
                        "field": field.name,
                        "pipeline_ids": sorted(suspect_pids),
                    },
                    "evidence": evidence,
                    "suggested": None,
                    "informational": True,
                }
            )
    return items
