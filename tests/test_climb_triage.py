"""Tests for the triage engine (M8a). TDD: tests written before implementation.

Each test crafts a minimal synthetic run in a tmp store and asserts the triage
signals fire (or don't) as expected. No network, no LLM — pure deterministic logic.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ezpz.core.document import ABSENT, Document
from ezpz.core.result import ErrorInfo, ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.score import FieldScore
from ezpz.core.task import FieldSpec, ScorerRef, Task
from ezpz.core.values import ValueType
from ezpz.store.sqlite import SqliteStore

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _store(tmp_path) -> SqliteStore:
    s = SqliteStore(str(tmp_path / "db.sqlite"))
    s.init_db()
    return s


def _task(*fields: tuple) -> Task:
    """Quick task builder: [(name, ValueType)]."""
    return Task(
        name="t",
        version="1",
        fields=[FieldSpec(name=n, type=t) for n, t in fields],
    )


def _pc(label: str) -> PipelineConfig:
    return PipelineConfig(adapter="fake", config={"label": label})


def _result(
    doc_id: str, pipeline_id: str, fields: dict, status: ResultStatus = ResultStatus.OK
) -> ExtractionResult:
    return ExtractionResult(
        doc_id=doc_id,
        pipeline_id=pipeline_id,
        status=status,
        fields={name: FieldValue(value=v) for name, v in fields.items()},
    )


def _error_result(
    doc_id: str, pipeline_id: str, error_class: str = "parse"
) -> ExtractionResult:
    return ExtractionResult(
        doc_id=doc_id,
        pipeline_id=pipeline_id,
        status=ResultStatus.ERROR,
        fields={},
        error=ErrorInfo(error_class=error_class, message="test error"),
    )


def _score(
    doc_id: str, pid: str, field: str, passed: bool, case: str = ""
) -> FieldScore:
    detail = {"case": case} if case else {}
    return FieldScore(
        doc_id=doc_id,
        pipeline_id=pid,
        field=field,
        scorer="exact",
        value=1.0 if passed else 0.0,
        passed=passed,
        detail=detail,
    )


def _seed(
    store: SqliteStore,
    run_id: str,
    pcs: list[PipelineConfig],
    task: Task,
    docs_gt: dict,
    results: list,
    scores: list,
) -> None:
    """Seed the store with a synthetic run — bypasses the executor for speed."""
    run = Run(
        run_id=run_id,
        dataset_ref="ds@1",
        task_ref=f"{task.name}@{task.version}",
        pipelines=pcs,
        scorers=[ScorerRef(name="exact")],
        status=RunStatus.COMPLETE,
    )
    store.save_run(run)
    store.save_task(task)
    for doc_id, gt in docs_gt.items():
        store.save_document(
            Document(doc_id=doc_id, slug=doc_id, path=f"docs/{doc_id}.txt"), "ds@1"
        )
        if gt is not None:
            store.save_ground_truth(run_id, doc_id, gt)
    for r in results:
        store.save_result(run_id, r)
    store.save_scores(run_id, scores)


# ---------------------------------------------------------------------------
# Signal tests
# ---------------------------------------------------------------------------


def test_consensus_vs_gt_fires_when_majority_wrong(tmp_path):
    """Two of three pipelines predict the same wrong value → consensus fires."""
    from ezpz.climb.triage import triage_queue

    task = _task(("name", ValueType.STRING))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2, pc3],
        task,
        {doc: {"name": "Correct Corp"}},
        [
            _result(doc, p1, {"name": "Wrong Inc"}),
            _result(doc, p2, {"name": "Wrong Inc"}),
            _result(doc, p3, {"name": "Correct Corp"}),
        ],
        [
            _score(doc, p1, "name", False),
            _score(doc, p2, "name", False),
            _score(doc, p3, "name", True),
        ],
    )

    store = _store(tmp_path)
    queue = triage_queue(store, "run1")
    consensus = [i for i in queue if i["kind"] == "consensus_vs_gt"]
    assert consensus, "consensus_vs_gt should fire"
    item = consensus[0]
    assert item["affected"]["field"] == "name"
    assert item["affected"]["doc_id"] == doc
    assert sorted(item["affected"]["pipeline_ids"]) == sorted([p1, p2])
    assert item["suggested"]["fix_type"] == "gt_correction"
    assert item["suggested"]["patch"]["proposed"]["value"] == "Wrong Inc"


def test_consensus_vs_gt_no_fire_when_minority_wrong(tmp_path):
    """One of three pipelines wrong → majority agrees with GT → no consensus signal."""
    from ezpz.climb.triage import triage_queue

    task = _task(("name", ValueType.STRING))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2, pc3],
        task,
        {doc: {"name": "Correct Corp"}},
        [
            _result(doc, p1, {"name": "Wrong Inc"}),
            _result(doc, p2, {"name": "Correct Corp"}),
            _result(doc, p3, {"name": "Correct Corp"}),
        ],
        [
            _score(doc, p1, "name", False),
            _score(doc, p2, "name", True),
            _score(doc, p3, "name", True),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    assert not any(i["kind"] == "consensus_vs_gt" for i in queue)


def test_consensus_no_fire_when_only_errored_pipelines_agree(tmp_path):
    """Two errored pipelines (no prediction at all) + one correct → NO consensus.

    Regression guard: errored results store no fields, so they have no prediction for
    the cell.  They must be EXCLUDED from consensus grouping — otherwise two errored
    pipelines would form a fake `None` consensus and propose nulling a correct GT.
    """
    from ezpz.climb.triage import triage_queue

    task = _task(("name", ValueType.STRING))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2, pc3],
        task,
        {doc: {"name": "Correct Corp"}},
        [
            _error_result(doc, p1, "transport"),
            _error_result(doc, p2, "timeout"),
            _result(doc, p3, {"name": "Correct Corp"}),
        ],
        [
            _score(doc, p3, "name", True),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    consensus = [i for i in queue if i["kind"] == "consensus_vs_gt"]
    assert not consensus, (
        "errored pipelines have no prediction and must not form a consensus; "
        f"got {consensus}"
    )


def test_hallucination_on_absent_fires_when_pipelines_agree(tmp_path):
    """GT is ABSENT, two pipelines predict the same value → hallucination signal fires."""
    from ezpz.climb.triage import triage_queue

    task = _task(("po_number", ValueType.STRING))
    pc1, pc2 = _pc("p1"), _pc("p2")
    p1, p2 = pc1.config_hash, pc2.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2],
        task,
        {doc: {"po_number": ABSENT}},
        [
            _result(doc, p1, {"po_number": "PO-999"}),
            _result(doc, p2, {"po_number": "PO-999"}),
        ],
        [
            _score(doc, p1, "po_number", False, case="hallucination"),
            _score(doc, p2, "po_number", False, case="hallucination"),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    hall = [i for i in queue if i["kind"] == "hallucination_on_absent"]
    assert hall, "hallucination_on_absent should fire"
    item = hall[0]
    assert item["suggested"]["fix_type"] == "gt_correction"
    assert item["suggested"]["patch"]["current"]["state"] == "absent"
    assert item["suggested"]["patch"]["proposed"]["state"] == "present"


def test_near_miss_fires_on_case_difference(tmp_path):
    """Predicted 'apple inc' vs GT 'Apple Inc' → near_miss fires."""
    from ezpz.climb.triage import triage_queue

    task = _task(("vendor", ValueType.STRING))
    pc1 = _pc("p1")
    p1 = pc1.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1],
        task,
        {doc: {"vendor": "Apple Inc"}},
        [_result(doc, p1, {"vendor": "apple inc"})],
        [_score(doc, p1, "vendor", False)],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    nm = [i for i in queue if i["kind"] == "near_miss"]
    assert nm, "near_miss should fire for case difference"
    assert nm[0]["suggested"]["fix_type"] == "scorer_config"


def test_near_miss_fires_on_punctuation_difference(tmp_path):
    """Predicted 'Apple Inc.' vs GT 'Apple Inc' → near_miss fires."""
    from ezpz.climb.triage import triage_queue

    task = _task(("vendor", ValueType.STRING))
    pc1 = _pc("p1")
    p1 = pc1.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1],
        task,
        {doc: {"vendor": "Apple Inc"}},
        [_result(doc, p1, {"vendor": "Apple Inc."})],
        [_score(doc, p1, "vendor", False)],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    nm = [i for i in queue if i["kind"] == "near_miss"]
    assert nm, "near_miss should fire for punctuation difference"


def test_near_miss_does_not_fire_on_clearly_wrong(tmp_path):
    """Predicted 'XYZ Corp' vs GT 'Apple Inc' — clearly wrong, not a near-miss."""
    from ezpz.climb.triage import triage_queue

    task = _task(("vendor", ValueType.STRING))
    pc1 = _pc("p1")
    p1 = pc1.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1],
        task,
        {doc: {"vendor": "Apple Inc"}},
        [_result(doc, p1, {"vendor": "XYZ Corp"})],
        [_score(doc, p1, "vendor", False)],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    nm = [i for i in queue if i["kind"] == "near_miss"]
    assert not nm, "near_miss should NOT fire for clearly wrong predictions"


def test_systematic_field_fires_when_all_pipelines_below_half(tmp_path):
    """All pipelines < 0.5 accuracy on a field with ≥3 labeled docs → systematic fires."""
    from ezpz.climb.triage import triage_queue

    task = _task(("ambiguous_field", ValueType.STRING))
    pc1, pc2 = _pc("p1"), _pc("p2")
    p1, p2 = pc1.config_hash, pc2.config_hash
    docs = [f"doc{i}" for i in range(4)]  # 4 labeled docs

    results = []
    scores = []
    docs_gt = {}
    for doc in docs:
        docs_gt[doc] = {"ambiguous_field": "gt_value"}
        results.append(_result(doc, p1, {"ambiguous_field": "wrong"}))
        results.append(_result(doc, p2, {"ambiguous_field": "also_wrong"}))
        scores.append(_score(doc, p1, "ambiguous_field", False))
        scores.append(_score(doc, p2, "ambiguous_field", False))

    _seed(_store(tmp_path), "run1", [pc1, pc2], task, docs_gt, results, scores)

    queue = triage_queue(_store(tmp_path), "run1")
    sys_items = [i for i in queue if i["kind"] == "systematic_field"]
    assert sys_items, "systematic_field should fire"
    item = sys_items[0]
    assert item["affected"]["field"] == "ambiguous_field"
    assert item["affected"]["doc_id"] is None
    assert item["suggested"]["fix_type"] == "field_description"
    assert item["evidence"], "systematic_field must carry evidence rows"
    assert all(e["gt_state"] in ("present", "absent") for e in item["evidence"]), (
        "every systematic_field evidence row must carry an explicit gt_state"
    )


def test_systematic_field_no_fire_below_min_docs(tmp_path):
    """Only 2 labeled docs (< 3) → systematic_field should not fire."""
    from ezpz.climb.triage import triage_queue

    task = _task(("field", ValueType.STRING))
    pc1 = _pc("p1")
    p1 = pc1.config_hash

    results = []
    scores = []
    docs_gt = {}
    for doc in ["doc1", "doc2"]:
        docs_gt[doc] = {"field": "gt"}
        results.append(_result(doc, p1, {"field": "wrong"}))
        scores.append(_score(doc, p1, "field", False))

    _seed(_store(tmp_path), "run1", [pc1], task, docs_gt, results, scores)

    queue = triage_queue(_store(tmp_path), "run1")
    assert not any(i["kind"] == "systematic_field" for i in queue)


def test_single_outlier_fires_when_one_pipeline_fails(tmp_path):
    """Exactly 1 pipeline fails where 2+ pass → single_outlier fires."""
    from ezpz.climb.triage import triage_queue

    task = _task(("amount", ValueType.STRING))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2, pc3],
        task,
        {doc: {"amount": "100"}},
        [
            _result(doc, p1, {"amount": "99"}),
            _result(doc, p2, {"amount": "100"}),
            _result(doc, p3, {"amount": "100"}),
        ],
        [
            _score(doc, p1, "amount", False),
            _score(doc, p2, "amount", True),
            _score(doc, p3, "amount", True),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    outliers = [i for i in queue if i["kind"] == "single_outlier"]
    assert outliers, "single_outlier should fire"
    item = outliers[0]
    assert item["affected"]["pipeline_ids"] == [p1]
    assert item["suggested"]["fix_type"] == "pipeline_prompt"
    assert item["evidence"], "single_outlier must carry evidence rows"
    assert all(e["gt_state"] == "present" for e in item["evidence"]), (
        "every single_outlier evidence row must carry an explicit gt_state"
    )


def test_error_bucket_fires_for_error_results(tmp_path):
    """Multiple errored results → error_bucket fires."""
    from ezpz.climb.triage import triage_queue

    task = _task(("f", ValueType.STRING))
    pc1 = _pc("p1")
    p1 = pc1.config_hash

    _seed(
        _store(tmp_path),
        "run1",
        [pc1],
        task,
        {"d1": None, "d2": None, "d3": None},
        [
            _error_result("d1", p1, "parse"),
            _error_result("d2", p1, "parse"),
            _error_result("d3", p1, "parse"),
        ],
        [],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    buckets = [i for i in queue if i["kind"] == "error_bucket"]
    assert buckets, "error_bucket should fire"
    item = buckets[0]
    assert item["affected"]["pipeline_ids"] == [p1]
    assert item["affected"]["doc_id"] is None
    assert item["affected"]["field"] is None


def test_normalizer_suspect_fires_on_canonical_case_mismatch(tmp_path):
    """Canonical forms differ only by case → normalizer_suspect fires.

    Uses a LIST field because near_miss has no LIST handler (so near_miss won't suppress
    normalizer_suspect via de-dup).  str(["a","b"]).lower() == str(["A","B"]).lower() is
    True, but the canonical list values are not equal → normalizer_suspect fires.
    """
    from ezpz.climb.triage import triage_queue

    # LIST field with no item spec → normalize passes the list through unchanged
    task = _task(("tags", ValueType.LIST))
    pc1 = _pc("p1")
    p1 = pc1.config_hash
    doc = "doc1"

    # pred canonical = ["a", "b"]
    # gt raw = ["A", "B"], normalize_value(["A","B"], LIST without item spec) = ["A", "B"]
    # ["a","b"] != ["A","B"] → score fails
    # str(["a","b"]).lower() == str(["A","B"]).lower() → True → normalizer_suspect fires
    # near_miss: LIST type has no handler → does NOT fire
    _seed(
        _store(tmp_path),
        "run1",
        [pc1],
        task,
        {doc: {"tags": ["A", "B"]}},
        [_result(doc, p1, {"tags": ["a", "b"]})],
        [_score(doc, p1, "tags", False)],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    suspects = [i for i in queue if i["kind"] == "normalizer_suspect"]
    assert suspects, (
        "normalizer_suspect should fire when str reps match after lowercase"
    )
    item = suspects[0]
    assert item.get("informational") is True
    assert item["suggested"] is None
    assert item["evidence"] and all(
        e["gt_state"] == "present" for e in item["evidence"]
    ), "every normalizer_suspect evidence row must carry an explicit gt_state"


# ---------------------------------------------------------------------------
# De-dupe: higher-weight kind wins on the same cell
# ---------------------------------------------------------------------------


def test_dedup_consensus_beats_near_miss_on_same_cell(tmp_path):
    """consensus_vs_gt (weight 3.0) and near_miss (weight 2.0) both fire for same cell
    → only consensus_vs_gt appears in the output."""
    from ezpz.climb.triage import triage_queue

    task = _task(("name", ValueType.STRING))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "doc1"

    # p1 and p2 both predict "apple inc" (near-miss of "Apple Inc" AND consensus wrong)
    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2, pc3],
        task,
        {doc: {"name": "Apple Inc"}},
        [
            _result(doc, p1, {"name": "apple inc"}),
            _result(doc, p2, {"name": "apple inc"}),
            _result(doc, p3, {"name": "Apple Inc"}),
        ],
        [
            _score(doc, p1, "name", False),
            _score(doc, p2, "name", False),
            _score(doc, p3, "name", True),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    kinds = {
        i["kind"]
        for i in queue
        if i["affected"]["doc_id"] == doc and i["affected"]["field"] == "name"
    }
    # Only the higher-weight kind should appear
    assert "consensus_vs_gt" in kinds
    assert "near_miss" not in kinds, (
        "near_miss should be suppressed by higher-weight consensus"
    )


# ---------------------------------------------------------------------------
# Ranking + determinism
# ---------------------------------------------------------------------------


def test_rank_order_deterministic_and_sorted(tmp_path):
    """Same inputs → same order; sorted by rank desc."""
    from ezpz.climb.triage import triage_queue

    task = _task(("f1", ValueType.STRING), ("f2", ValueType.STRING))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "d1"

    # Both consensus_vs_gt items for different fields
    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2, pc3],
        task,
        {doc: {"f1": "correct1", "f2": "correct2"}},
        [
            _result(doc, p1, {"f1": "wrong1", "f2": "wrong2"}),
            _result(doc, p2, {"f1": "wrong1", "f2": "wrong2"}),
            _result(doc, p3, {"f1": "correct1", "f2": "correct2"}),
        ],
        [
            _score(doc, p1, "f1", False),
            _score(doc, p2, "f1", False),
            _score(doc, p3, "f1", True),
            _score(doc, p1, "f2", False),
            _score(doc, p2, "f2", False),
            _score(doc, p3, "f2", True),
        ],
    )

    store = _store(tmp_path)
    q1 = triage_queue(store, "run1")
    q2 = triage_queue(store, "run1")
    assert [i["id"] for i in q1] == [i["id"] for i in q2], "must be deterministic"
    ranks = [i["rank"] for i in q1]
    assert ranks == sorted(ranks, reverse=True), "must be sorted by rank desc"


def test_stable_ids_across_two_calls(tmp_path):
    """IDs are stable — same content always produces the same id."""
    from ezpz.climb.triage import triage_queue

    task = _task(("vendor", ValueType.STRING))
    pc1 = _pc("p1")
    p1 = pc1.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1],
        task,
        {doc: {"vendor": "Apple Inc"}},
        [_result(doc, p1, {"vendor": "apple inc"})],
        [_score(doc, p1, "vendor", False)],
    )

    store = _store(tmp_path)
    ids1 = {i["id"] for i in triage_queue(store, "run1")}
    ids2 = {i["id"] for i in triage_queue(store, "run1")}
    assert ids1 == ids2


# ---------------------------------------------------------------------------
# GT state distinctions
# ---------------------------------------------------------------------------


def test_absent_gt_handled_separately_from_not_labeled(tmp_path):
    """ABSENT field (GT explicitly absent) vs not-labeled field are handled differently.

    ABSENT field with consensus hallucination → hallucination_on_absent fires.
    Not-labeled field → no signal (can't score what isn't labeled).
    """
    from ezpz.climb.triage import triage_queue

    task = _task(("po", ValueType.STRING), ("ref", ValueType.STRING))
    pc1, pc2 = _pc("p1"), _pc("p2")
    p1, p2 = pc1.config_hash, pc2.config_hash
    doc = "doc1"

    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2],
        task,
        # "po" is ABSENT (explicitly), "ref" is not labeled (key absent from GT)
        {doc: {"po": ABSENT}},
        [
            _result(doc, p1, {"po": "PO-123", "ref": "REF-XYZ"}),
            _result(doc, p2, {"po": "PO-123", "ref": "REF-XYZ"}),
        ],
        [
            _score(doc, p1, "po", False, case="hallucination"),
            _score(doc, p2, "po", False, case="hallucination"),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    hall = [i for i in queue if i["kind"] == "hallucination_on_absent"]
    assert hall, "hallucination_on_absent should fire for ABSENT GT"

    # "ref" field is not labeled → no signal about it
    ref_items = [i for i in queue if i["affected"].get("field") == "ref"]
    assert not ref_items, "no signal for not-labeled 'ref' field"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_run_returns_empty_queue(tmp_path):
    """A run with no scores and no results yields an empty queue."""
    from ezpz.climb.triage import triage_queue

    task = _task(("f", ValueType.STRING))
    pc1 = _pc("p1")
    run = Run(
        run_id="empty",
        dataset_ref="ds@1",
        task_ref="t@1",
        pipelines=[pc1],
        scorers=[ScorerRef(name="exact")],
        status=RunStatus.COMPLETE,
    )
    store = _store(tmp_path)
    store.save_run(run)
    store.save_task(task)

    queue = triage_queue(store, "empty")
    assert queue == []


def test_limit_truncates_queue(tmp_path):
    """The limit parameter caps the output length."""
    from ezpz.climb.triage import triage_queue

    task = _task(*[(f"f{i}", ValueType.STRING) for i in range(20)])
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "d1"

    docs_gt = {doc: {f"f{i}": f"correct{i}" for i in range(20)}}
    results = [
        _result(doc, pid, {f"f{i}": "wrong" for i in range(20)}) for pid in [p1, p2, p3]
    ]
    scores = [
        _score(doc, pid, f"f{i}", False) for pid in [p1, p2, p3] for i in range(20)
    ]

    _seed(_store(tmp_path), "run1", [pc1, pc2, pc3], task, docs_gt, results, scores)

    store = _store(tmp_path)
    assert len(triage_queue(store, "run1", limit=5)) == 5
    assert len(triage_queue(store, "run1", limit=3)) == 3


# ---------------------------------------------------------------------------
# F1 tests: patch must carry RAW values, not display strings
# ---------------------------------------------------------------------------


def _project(tmp_path) -> Path:
    """Copy examples/ into tmp_path so GT files can be mutated safely."""
    root = tmp_path / "project"
    shutil.copytree(str(EXAMPLES), str(root))
    return root


def _run_experiment(tmp_path, root: Path):
    """Run the fake_invoice_smoke experiment from the copied project root."""
    from ezpz.adapters.registry import get_adapter
    from ezpz.config.experiment import ExperimentConfig, resolve_dataset, resolve_task
    from ezpz.engine.cache import RawResponseCache
    from ezpz.engine.executor import Executor
    from ezpz.store.blobs import BlobStore

    db = str(tmp_path / "db.sqlite")
    store = SqliteStore(db)
    store.init_db()
    blobs = BlobStore(str(tmp_path / "blobs"))
    cache = RawResponseCache(store, blobs)
    exp = ExperimentConfig.load_yaml(
        str(root / "experiments" / "fake_invoice_smoke.yaml")
    )
    dataset = resolve_dataset(str(root), exp.dataset)
    task = resolve_task(str(root), exp.task)
    pipelines = [get_adapter(p.adapter)(p) for p in exp.pipelines]
    run = Run(
        run_id="r1",
        dataset_ref=exp.dataset,
        task_ref=exp.task,
        pipelines=exp.pipelines,
        scorers=exp.scorers,
        options=exp.options,
        status=RunStatus.RUNNING,
    )
    Executor(store, cache).run(run, dataset, task, pipelines, exp.scorers)
    return db, store, blobs, cache, exp


def test_consensus_patch_carries_raw_currency_value(tmp_path):
    """F1: consensus_vs_gt patch must carry raw JSON-able values, not display strings.

    Currency field GT = {"amount": "219.00", "currency": "USD"}.
    Two pipelines agree on wrong value {"amount": "100.00", "currency": "USD"}.
    patch.current.value and patch.proposed.value must be dicts, not "219.00 USD" strings.
    """
    from ezpz.climb.triage import triage_queue
    from ezpz.core.values import ValueType

    task = _task(("total_amount", ValueType.CURRENCY))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "doc1"

    # GT is 219.00 USD; p1 and p2 predict 100.00 USD (wrong consensus)
    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2, pc3],
        task,
        {doc: {"total_amount": {"amount": "219.00", "currency": "USD"}}},
        [
            _result(doc, p1, {"total_amount": {"amount": "100.00", "currency": "USD"}}),
            _result(doc, p2, {"total_amount": {"amount": "100.00", "currency": "USD"}}),
            _result(doc, p3, {"total_amount": {"amount": "219.00", "currency": "USD"}}),
        ],
        [
            _score(doc, p1, "total_amount", False),
            _score(doc, p2, "total_amount", False),
            _score(doc, p3, "total_amount", True),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    items = [i for i in queue if i["kind"] == "consensus_vs_gt"]
    assert items, "consensus_vs_gt should fire"
    patch = items[0]["suggested"]["patch"]

    # current and proposed must be raw dict values, not display strings
    cur = patch["current"]
    prop = patch["proposed"]
    assert isinstance(cur["value"], dict), (
        f"patch.current.value must be a dict, got {cur['value']!r}"
    )
    assert isinstance(prop["value"], dict), (
        f"patch.proposed.value must be a dict, got {prop['value']!r}"
    )
    assert cur["value"].get("amount") == "219.00"
    assert prop["value"].get("amount") == "100.00"


def test_consensus_currency_patch_apply_round_trip(tmp_path):
    """F1 e2e: currency consensus patch → apply → drift guard passes.

    The flagship broken case: currency GT is stored as a dict, patch must carry that
    same dict form so _matches_before's equality check passes.
    """
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal
    from ezpz.climb.triage import triage_queue
    from ezpz.store.blobs import BlobStore

    root = _project(tmp_path)
    _run_experiment(tmp_path, root)  # exercise project layout; unused artifacts discarded

    # Find the doc and rewrite its GT so total_amount is a wrong currency value,
    # and add two pipelines with the "right" currency consensus

    # Seed a separate store with a currency scenario
    task2 = _task(("total_amount", ValueType.CURRENCY))
    pc1, pc2, pc3 = _pc("p1"), _pc("p2"), _pc("p3")
    p1, p2, p3 = pc1.config_hash, pc2.config_hash, pc3.config_hash
    doc = "doc_currency"

    store2 = _store(tmp_path / "store2")
    blobs2 = BlobStore(str(tmp_path / "blobs2"))
    store2.save_document(
        Document(doc_id=doc, slug=doc, path="docs/currency.txt"),
        "ds@1",
    )
    gt_dir = tmp_path / "datasets" / "ds" / "gt"
    gt_dir.mkdir(parents=True)
    gt_path = gt_dir / "currency.json"
    # GT on disk: 219.00 USD
    gt_disk = {"doc_id": doc, "fields": {"total_amount": {"amount": "219.00", "currency": "USD"}}}
    gt_path.write_text(json.dumps(gt_disk, indent=2) + "\n")

    # Store doc with ground_truth_path
    from ezpz.core.document import Document as Doc2
    store2.save_document(
        Doc2(doc_id=doc, slug=doc, path="docs/currency.txt",
             ground_truth_path="gt/currency.json"),
        "ds@1",
    )
    store2.save_ground_truth("run2", doc, {"total_amount": {"amount": "219.00", "currency": "USD"}})

    _seed(
        store2,
        "run2",
        [pc1, pc2, pc3],
        task2,
        {},  # GT already saved above
        [
            _result(doc, p1, {"total_amount": {"amount": "100.00", "currency": "USD"}}),
            _result(doc, p2, {"total_amount": {"amount": "100.00", "currency": "USD"}}),
            _result(doc, p3, {"total_amount": {"amount": "219.00", "currency": "USD"}}),
        ],
        [
            _score(doc, p1, "total_amount", False),
            _score(doc, p2, "total_amount", False),
            _score(doc, p3, "total_amount", True),
        ],
    )

    queue = triage_queue(store2, "run2")
    items = [i for i in queue if i["kind"] == "consensus_vs_gt"]
    assert items, "consensus_vs_gt should fire"
    sugg = items[0]["suggested"]
    patch_current = sugg["patch"]["current"]
    patch_proposed = sugg["patch"]["proposed"]

    # Build gt_correction proposal from the suggested patch
    p = create_proposal(
        store2,
        run_id="run2",
        fix_type="gt_correction",
        target=sugg["target"],
        patch={
            "doc_id": sugg["target"]["doc_id"],
            "changes": [{
                "field": sugg["target"]["field"],
                "before": patch_current,
                "after": patch_proposed,
            }],
        },
        rationale="triage-derived",
        created_by="test",
    )

    root2 = tmp_path
    result = apply_proposal(store2, blobs2, str(root2), str(tmp_path / "store2" / "db.sqlite"), p.proposal_id)
    assert result["status"] == "applied", (
        f"expected applied, got {result!r} — likely drift guard failed due to display-string in patch"
    )


def test_null_consensus_maps_to_absent_patch(tmp_path):
    """F1: null/empty consensus (pipelines predict None for a present-GT field) → proposed patch = absent."""
    from ezpz.climb.triage import triage_queue

    task = _task(("amount", ValueType.NUMBER))
    pc1, pc2 = _pc("p1"), _pc("p2")
    p1, p2 = pc1.config_hash, pc2.config_hash
    doc = "doc1"

    # GT is 100; both pipelines predict None (null)
    _seed(
        _store(tmp_path),
        "run1",
        [pc1, pc2],
        task,
        {doc: {"amount": 100}},
        [
            _result(doc, p1, {"amount": None}),
            _result(doc, p2, {"amount": None}),
        ],
        [
            _score(doc, p1, "amount", False),
            _score(doc, p2, "amount", False),
        ],
    )

    queue = triage_queue(_store(tmp_path), "run1")
    items = [i for i in queue if i["kind"] == "consensus_vs_gt"]
    assert items, "consensus_vs_gt should fire when pipelines agree on None"
    patch = items[0]["suggested"]["patch"]
    proposed = patch["proposed"]
    assert proposed["state"] == "absent", (
        f"null consensus should map to 'absent', not {proposed!r}"
    )
