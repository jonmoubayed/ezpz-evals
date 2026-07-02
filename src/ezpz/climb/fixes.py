"""Free apply/undo paths for hill-climbing proposals (M8b).

Handles gt_correction and scorer_config (the free fixes — no API spend required, only
a re-score of already-cached raws).  Paid fix types (field_description, task_instructions,
pipeline_prompt) return {"status": "unsupported"} without touching the ledger; they land
in M8c.

Thread safety: one apply at a time via _APPLY_LOCK (non-blocking; returns {"status": "busy"}
if held).  Mirror pattern from ezpz.ui.launch._LOCK.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional

from ezpz.climb.ledger import GtState, get_proposal, set_status
from ezpz.engine.cache import RawResponseCache
from ezpz.engine.rescore import rescore_run
from ezpz.store.blobs import BlobStore
from ezpz.store.sqlite import SqliteStore

_APPLY_LOCK = threading.Lock()

# Terminal statuses from which apply is not allowed
_APPLY_ALLOWED_STATUSES = {"proposed", "approved"}

# Paid fix types that are not yet implemented (M8c seam)
_PAID_FIX_TYPES = {"field_description", "task_instructions", "pipeline_prompt"}


def _norm_scorer_refs(scorers: Optional[list]) -> Optional[list]:
    """Normalize scorer-ref dicts for drift comparison.

    core/task.py's ScorerRef defaults config to {}, so YAML entries written without a
    config key, with config: null, or with config: {} all mean the same thing.  Treat
    them as equal wherever scorer lists are compared (apply AND undo drift guards).
    None (no per-field override at all) stays None — distinct from an empty list.
    """
    if scorers is None:
        return None
    return [{"name": s.get("name"), "config": s.get("config") or {}} for s in scorers]


def _disk_gt_state(fields: dict, field_name: str) -> tuple[str, Any]:
    """Return (state, value) for a field from the raw fields dict (as stored in the GT file)."""
    if field_name not in fields:
        return "not_labeled", None
    val = fields[field_name]
    if val == "__ABSENT__":
        return "absent", None
    return "present", val


def _matches_before(fields: dict, field_name: str, before: GtState) -> tuple[bool, str]:
    """Check if the disk state matches the expected 'before' state. Returns (ok, reason)."""
    disk_state, disk_val = _disk_gt_state(fields, field_name)
    if before.state != disk_state:
        return False, (
            f"field '{field_name}': expected state '{before.state}' "
            f"but disk has '{disk_state}'"
        )
    if before.state == "present" and disk_val != before.value:
        return False, (
            f"field '{field_name}': expected value {before.value!r} "
            f"but disk has {disk_val!r}"
        )
    return True, ""


def _apply_gt_state(fields: dict, field_name: str, after: GtState) -> None:
    """Mutate the fields dict to reflect the 'after' state."""
    if after.state == "present":
        fields[field_name] = after.value
    elif after.state == "absent":
        fields[field_name] = "__ABSENT__"
    else:  # not_labeled
        fields.pop(field_name, None)


def _apply_gt_correction(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    proposal_id: str,
    p: Any,
) -> dict:
    """Execute a gt_correction proposal: drift check → snapshot → edit → re-pin → rescore."""
    run = store.load_run(p.run_id)
    dataset_name = run.dataset_ref.partition("@")[0]
    doc_id = p.patch["doc_id"]

    # Load doc to find the GT file path
    docs = store.load_documents([doc_id])
    doc = docs.get(doc_id)
    if doc is None:
        result = {"error": f"document '{doc_id}' not found in store"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    if not doc.ground_truth_path:
        result = {"error": f"document '{doc_id}' has no ground_truth_path"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    gt_path = Path(root) / "datasets" / dataset_name / doc.ground_truth_path

    # Load current disk state (file may not exist yet)
    created_file = False
    if gt_path.exists():
        current_bytes = gt_path.read_bytes()
        gt_data = json.loads(current_bytes)
        current_fields: dict = gt_data.get("fields", {})
    else:
        current_bytes = None
        current_fields = {}
        created_file = True

    changes = p.patch["changes"]

    # Drift guard: every change's 'before' must match current disk state
    for change in changes:
        before = GtState.model_validate(change["before"])
        ok, reason = _matches_before(current_fields, change["field"], before)
        if not ok:
            result = {"error": f"drift: {reason}"}
            set_status(store, proposal_id, "failed", result=result)
            return {"status": "failed", "proposal_id": proposal_id, **result}

    # Snapshot: blob of current bytes (or None for a new file)
    if created_file:
        before_blob = None
    else:
        before_blob = blobs.put(current_bytes)

    # Apply changes to a copy of the fields dict
    new_fields = dict(current_fields)
    for change in changes:
        after = GtState.model_validate(change["after"])
        _apply_gt_state(new_fields, change["field"], after)

    # Build and write the new GT file (2-space indent + trailing newline)
    if created_file:
        new_gt_data = {"doc_id": doc_id, "fields": new_fields}
    else:
        new_gt_data = dict(gt_data)
        new_gt_data["fields"] = new_fields
    new_bytes = (json.dumps(new_gt_data, indent=2) + "\n").encode()
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_bytes(new_bytes)
    after_blob = blobs.put(new_bytes)

    # Re-pin the target run's GT with the updated fields
    store.save_ground_truth(p.run_id, doc_id, new_fields)

    # Rescore the affected doc only
    cache = RawResponseCache(store, blobs)
    delta = rescore_run(store, cache, p.run_id, only_doc_ids={doc_id})

    result_dict: dict = {"delta": delta}
    if created_file:
        result_dict["created_file"] = True
    set_status(
        store,
        proposal_id,
        "applied",
        result=result_dict,
        before_blob=before_blob,
        after_blob=after_blob,
    )
    return {
        "status": "applied",
        "proposal_id": proposal_id,
        "delta": delta,
        **({} if not created_file else {"created_file": True}),
    }


def _apply_scorer_config(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    proposal_id: str,
    p: Any,
) -> dict:
    """Execute a scorer_config proposal: drift check → snapshot → edit YAML → rescore."""
    import yaml

    from ezpz.config.experiment import resolve_task

    run = store.load_run(p.run_id)
    task_name = run.task_ref.partition("@")[0]
    task_path = Path(root) / "tasks" / f"{task_name}.yaml"

    if not task_path.exists():
        result = {"error": f"task file not found: {task_path}"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    current_bytes = task_path.read_bytes()
    task_data = yaml.safe_load(current_bytes)

    # Find the target field in the YAML
    target_field_name = p.patch["field"]
    field_entry = next(
        (f for f in task_data.get("fields", []) if f.get("name") == target_field_name),
        None,
    )
    if field_entry is None:
        result = {
            "error": f"field '{target_field_name}' not found in task '{task_name}'"
        }
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    # Drift guard: current version and current scorers must match patch.before
    current_version = str(task_data.get("version", ""))
    bump = p.patch["bump_version"]
    if current_version != str(bump["from"]):
        result = {
            "error": (
                f"drift: task version is '{current_version}' "
                f"but patch expects '{bump['from']}'"
            )
        }
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    current_scorers = field_entry.get("scorers")  # None if no per-field override
    expected_before = p.patch.get("before")  # None means "field had no scorer override"
    if _norm_scorer_refs(current_scorers) != _norm_scorer_refs(expected_before):
        result = {
            "error": (
                f"drift: field '{target_field_name}' scorers are "
                f"{current_scorers!r} but patch expects {expected_before!r}"
            )
        }
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    # Snapshot
    before_blob = blobs.put(current_bytes)

    # Edit the YAML in-place: set new scorers and bump version
    field_entry["scorers"] = p.patch["after"]
    task_data["version"] = bump["to"]

    new_bytes = yaml.safe_dump(task_data, sort_keys=False).encode()
    task_path.write_bytes(new_bytes)
    after_blob = blobs.put(new_bytes)

    # Do NOT re-pin the task row — the pinned task is the immutable record of what ran.
    # Rescore using the edited YAML as override (cache keys still use the pinned hash).
    cache = RawResponseCache(store, blobs)
    scoring_task = resolve_task(root, run.task_ref)
    delta = rescore_run(store, cache, p.run_id, task_override=scoring_task)

    set_status(
        store,
        proposal_id,
        "applied",
        result={"delta": delta},
        before_blob=before_blob,
        after_blob=after_blob,
    )
    return {"status": "applied", "proposal_id": proposal_id, "delta": delta}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def apply_proposal(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    db_path: str,
    proposal_id: str,
    cap: Optional[float] = None,
) -> dict:
    """Apply a proposal.  Returns a status dict; never raises for expected failure modes.

    Returns
    -------
    {"status": "applied" | "failed" | "unsupported" | "busy" | "invalid_state", ...}
    """
    if not _APPLY_LOCK.acquire(blocking=False):
        return {"status": "busy", "proposal_id": proposal_id}

    try:
        p = get_proposal(store, proposal_id)

        if p.status not in _APPLY_ALLOWED_STATUSES:
            return {
                "status": "invalid_state",
                "proposal_id": proposal_id,
                "error": f"proposal status is '{p.status}'; expected proposed or approved",
            }

        # M8c seam: paid fix types are not yet implemented
        if p.fix_type in _PAID_FIX_TYPES:
            # Do NOT change ledger status
            return {
                "status": "unsupported",
                "proposal_id": proposal_id,
                "error": "paid fixes land in M8c",  # M8c
            }

        if p.fix_type == "gt_correction":
            return _apply_gt_correction(store, blobs, root, proposal_id, p)

        if p.fix_type == "scorer_config":
            return _apply_scorer_config(store, blobs, root, proposal_id, p)

        # Unknown fix type — should not reach here if ledger validation is correct
        result = {"error": f"unsupported fix_type '{p.fix_type}'"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    finally:
        _APPLY_LOCK.release()


def undo_proposal(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    db_path: str,
    proposal_id: str,
) -> dict:
    """Undo an applied proposal.  Returns a status dict; never raises for expected failures.

    Returns
    -------
    {"status": "undone" | "failed_undo" | "unsupported" | "busy" | "invalid_state", ...}

    "failed_undo" leaves the proposal in "applied" (its only legal next status is
    "undone") so the caller can inspect the reported drift and retry.
    """
    if not _APPLY_LOCK.acquire(blocking=False):
        return {"status": "busy", "proposal_id": proposal_id}

    try:
        p = get_proposal(store, proposal_id)

        if p.status != "applied":
            return {
                "status": "invalid_state",
                "proposal_id": proposal_id,
                "error": f"proposal status is '{p.status}'; undo requires 'applied'",
            }

        if p.fix_type == "gt_correction":
            return _undo_gt_correction(store, blobs, root, proposal_id, p)

        if p.fix_type == "scorer_config":
            return _undo_scorer_config(store, blobs, root, proposal_id, p)

        # M8c: undo for paid fix types lands with their apply paths. No ledger change —
        # "applied" only transitions to "undone", so a failed set_status here would raise.
        return {
            "status": "unsupported",
            "proposal_id": proposal_id,
            "error": f"undo for fix_type '{p.fix_type}' lands in M8c",
        }

    finally:
        _APPLY_LOCK.release()


# ---------------------------------------------------------------------------
# Undo helpers
# ---------------------------------------------------------------------------


def _undo_gt_correction(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    proposal_id: str,
    p: Any,
) -> dict:
    """Undo a gt_correction: restore disk file + pinned GT, then rescore.

    Failure paths return {"status": "failed_undo", ...} WITHOUT changing the ledger:
    "applied" only transitions to "undone", and the proposal must stay "applied" so
    the caller can inspect the drift and retry.  result_json is left untouched too —
    it carries the apply delta and the created_file flag a later retry needs.
    """
    run = store.load_run(p.run_id)
    dataset_name = run.dataset_ref.partition("@")[0]
    doc_id = p.patch["doc_id"]

    docs = store.load_documents([doc_id])
    doc = docs.get(doc_id)
    if doc is None or not doc.ground_truth_path:
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": f"document '{doc_id}' not found or has no ground_truth_path",
        }

    gt_path = Path(root) / "datasets" / dataset_name / doc.ground_truth_path

    # Load current pinned GT for drift check
    current_pinned = store.load_ground_truth(p.run_id, doc_id) or {}
    changes = p.patch["changes"]

    # Drift check: current pinned must match the 'after' state for each change
    for change in changes:
        after = GtState.model_validate(change["after"])
        ok, reason = _matches_before(current_pinned, change["field"], after)
        if not ok:
            return {
                "status": "failed_undo",
                "proposal_id": proposal_id,
                "error": f"drift on undo: {reason}",
            }

    # Restore disk file
    result_data = p.result or {}
    created_file = result_data.get("created_file", False)
    if created_file:
        # File was created by apply; undo by deleting it
        if gt_path.exists():
            gt_path.unlink()
    else:
        # Restore from blob (byte-identical)
        if p.before_blob is None:
            return {
                "status": "failed_undo",
                "proposal_id": proposal_id,
                "error": "before_blob is None but created_file is not set",
            }
        restored_bytes = blobs.get(p.before_blob)
        gt_path.write_bytes(restored_bytes)

    # Restore pinned GT: reverse-apply the patch (apply 'before' states to current pinned)
    new_pinned = dict(current_pinned)
    for change in changes:
        before = GtState.model_validate(change["before"])
        _apply_gt_state(new_pinned, change["field"], before)
    store.save_ground_truth(p.run_id, doc_id, new_pinned)

    # Rescore the affected doc (same call as apply)
    cache = RawResponseCache(store, blobs)
    delta = rescore_run(store, cache, p.run_id, only_doc_ids={doc_id})

    set_status(store, proposal_id, "undone", result={"delta": delta})
    return {"status": "undone", "proposal_id": proposal_id, "delta": delta}


def _undo_scorer_config(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    proposal_id: str,
    p: Any,
) -> dict:
    """Undo a scorer_config: drift check → restore YAML byte-identical → rescore.

    Failure paths return {"status": "failed_undo", ...} WITHOUT changing the ledger
    (same rationale as _undo_gt_correction: "applied" only transitions to "undone").
    """
    import yaml

    from ezpz.config.experiment import resolve_task

    run = store.load_run(p.run_id)
    task_name = run.task_ref.partition("@")[0]
    task_path = Path(root) / "tasks" / f"{task_name}.yaml"

    if p.before_blob is None:
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": "before_blob is None; cannot restore task YAML",
        }

    if not task_path.exists():
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": f"task file not found: {task_path}",
        }

    # Drift guard: the YAML on disk must still be what apply left behind —
    # version == bump_version.to and the field's scorers == patch.after (normalized).
    # A manually edited YAML must not be silently overwritten.
    task_data = yaml.safe_load(task_path.read_bytes())
    bump = p.patch["bump_version"]
    current_version = str(task_data.get("version", ""))
    if current_version != str(bump["to"]):
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": (
                f"drift on undo: task version is '{current_version}' "
                f"but apply left '{bump['to']}'"
            ),
        }
    target_field_name = p.patch["field"]
    field_entry = next(
        (f for f in task_data.get("fields", []) if f.get("name") == target_field_name),
        None,
    )
    if field_entry is None:
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": (
                f"drift on undo: field '{target_field_name}' no longer exists "
                f"in task '{task_name}'"
            ),
        }
    current_scorers = field_entry.get("scorers")
    if _norm_scorer_refs(current_scorers) != _norm_scorer_refs(p.patch["after"]):
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": (
                f"drift on undo: field '{target_field_name}' scorers are "
                f"{current_scorers!r} but apply left {p.patch['after']!r}"
            ),
        }

    # Restore YAML byte-identical from before_blob
    restored_bytes = blobs.get(p.before_blob)
    task_path.write_bytes(restored_bytes)

    # Rescore with the restored YAML as override (pinned task row is still the original)
    cache = RawResponseCache(store, blobs)
    scoring_task = resolve_task(root, run.task_ref)
    delta = rescore_run(store, cache, p.run_id, task_override=scoring_task)

    set_status(store, proposal_id, "undone", result={"delta": delta})
    return {"status": "undone", "proposal_id": proposal_id, "delta": delta}
