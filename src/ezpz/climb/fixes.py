"""Free and paid apply/undo paths for hill-climbing proposals (M8b + M8c).

Free fix types (gt_correction, scorer_config): re-score already-cached raws; no API spend.
Paid fix types (field_description, task_instructions, pipeline_prompt): launch a new run via
the UI run-launcher (budget-gated; status machine updates happen in the on_complete callback
that fires in the worker thread).

Thread safety: one apply at a time via _APPLY_LOCK (non-blocking; returns {"status": "busy"}
if held).  Mirror pattern from ezpz.ui.launch._LOCK.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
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

# Paid fix types that require a budget cap and launch a new run
_PAID_FIX_TYPES = {"field_description", "task_instructions", "pipeline_prompt"}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _merge_result(store: Any, proposal_id: str, extra: dict) -> dict:
    """Load the current proposal result and merge extra into it.

    Used by paid fix failure paths so previously recorded data (refused payload,
    new_run_id, etc.) is preserved across multiple apply attempts or on_complete
    callbacks.  Falls back to {} if the proposal can't be loaded.
    """
    try:
        current = store.load_proposal(proposal_id).result or {}
    except Exception:
        current = {}
    return {**current, **extra}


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


# ---------------------------------------------------------------------------
# Free fix: gt_correction
# ---------------------------------------------------------------------------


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

    # Snapshot: blob of current bytes (or None for a new file).
    # created_file ⇔ current_bytes is None; the None-check narrows the type for blobs.put.
    before_blob = None if current_bytes is None else blobs.put(current_bytes)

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


# ---------------------------------------------------------------------------
# Free fix: scorer_config
# ---------------------------------------------------------------------------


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
# Paid fix helpers: on_complete closure factory
# ---------------------------------------------------------------------------


def _make_on_complete(db_path: str, proposal_id: str, setup_done: threading.Event) -> Any:
    """Build the on_complete callback for paid fixes.

    The closure:
    - Waits for ``setup_done`` so the YAML write + proposal update always precede it.
    - Creates its own SqliteStore (worker thread; never reuses the caller's connection).
    - Updates proposal status to applied / failed, or result_json only for cancelled.
    - Never raises — any exception is swallowed defensively.
    """
    def on_complete(job: dict) -> None:
        # Wait for the caller to finish writing to disk and updating the proposal
        setup_done.wait(timeout=30.0)
        try:
            fresh_store = SqliteStore(db_path)
            existing = fresh_store.load_proposal(proposal_id)
            current_result: dict = existing.result or {}
            status = job.get("status")

            if status == "complete":
                merged = {
                    **current_result,
                    "job": "complete",
                    "new_run_id": job.get("run_id"),
                }
                set_status(fresh_store, proposal_id, "applied", result=merged)

            elif status == "failed":
                merged = {
                    **current_result,
                    "job": "failed",
                    "error": job.get("error", ""),
                }
                set_status(fresh_store, proposal_id, "failed", result=merged)

            elif status == "cancelled":
                # Keep current status; only update result_json
                merged = {**current_result, "job": "cancelled"}
                fresh_store.update_proposal(
                    proposal_id,
                    result_json=json.dumps(merged),
                    updated_at=_now(),
                )
        except Exception:
            pass  # closure must never raise

    return on_complete


# ---------------------------------------------------------------------------
# Paid fix: field_description
# ---------------------------------------------------------------------------


def _apply_field_description(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    db_path: str,
    proposal_id: str,
    p: Any,
    cap: Optional[float],
) -> dict:
    """Apply a field_description proposal: edit task YAML + launch a re-run."""
    import yaml
    from ezpz.core.task import Task
    from ezpz.ui.launch import launch

    if cap is None:
        return {"status": "needs_cap", "proposal_id": proposal_id}

    run = store.load_run(p.run_id)
    task_name = run.task_ref.partition("@")[0]
    task_path = Path(root) / "tasks" / f"{task_name}.yaml"

    if not task_path.exists():
        result = {"error": f"task file not found: {task_path}"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    current_bytes = task_path.read_bytes()
    task_data = yaml.safe_load(current_bytes)

    # Find the target field
    target_field_name = p.patch["field"]
    field_entry = next(
        (f for f in task_data.get("fields", []) if f.get("name") == target_field_name),
        None,
    )
    if field_entry is None:
        result = {"error": f"field '{target_field_name}' not found in task '{task_name}'"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    # Drift guard: version and current description must match patch expectations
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

    current_desc = field_entry.get("description")  # None if key absent
    expected_before = p.patch.get("before")  # None means "field had no description"
    if current_desc != expected_before:
        result = {
            "error": (
                f"drift: field '{target_field_name}' description is {current_desc!r} "
                f"but patch expects {expected_before!r}"
            )
        }
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    # Build edited Task IN MEMORY — do NOT write to disk yet
    new_task_data = dict(task_data)
    new_fields = []
    for f in task_data.get("fields", []):
        fe = dict(f)
        if fe.get("name") == target_field_name:
            after_desc = p.patch["after"]
            if after_desc is None:
                fe.pop("description", None)
            else:
                fe["description"] = after_desc
        new_fields.append(fe)
    new_task_data["fields"] = new_fields
    new_task_data["version"] = bump["to"]

    edited_task = Task.model_validate(new_task_data)

    # setup_done ensures on_complete waits until YAML is written and proposal is updated
    setup_done = threading.Event()
    callback = _make_on_complete(db_path, proposal_id, setup_done)

    job = launch(
        db_path, root, p.run_id,
        sample=0, cap=cap,
        task=edited_task,
        extra_env={"proposal_id": proposal_id},
        on_complete=callback,
    )

    if job["status"] == "busy":
        setup_done.set()  # unblock any spurious waits (shouldn't happen, but defensive)
        return {"status": "busy", "proposal_id": proposal_id}

    if job["status"] == "refused":
        setup_done.set()
        merged = _merge_result(store, proposal_id, {"refused": {"estimate_usd": job.get("estimate_usd")}})
        store.update_proposal(
            proposal_id,
            result_json=json.dumps(merged),
            updated_at=_now(),
        )
        return {
            "status": "refused",
            "proposal_id": proposal_id,
            "estimate_usd": job.get("estimate_usd"),
        }

    if job["status"] == "error":
        setup_done.set()
        merged = _merge_result(store, proposal_id, {"error": job.get("error")})
        store.update_proposal(
            proposal_id,
            result_json=json.dumps(merged),
            updated_at=_now(),
        )
        return {"status": "error", "proposal_id": proposal_id, "error": job.get("error")}

    if job["status"] != "running":
        # Unanticipated launch status: never raise, never write to disk, ledger untouched.
        # setup_done unblocks any started worker's on_complete so it can't stall on wait().
        setup_done.set()
        return {
            "status": "error",
            "proposal_id": proposal_id,
            "error": f"unexpected launch status: {job['status']}",
        }

    # status == "running" — NOW write the YAML to disk and snapshot
    new_yaml_bytes = yaml.safe_dump(new_task_data, sort_keys=False).encode()
    before_blob = blobs.put(current_bytes)
    task_path.write_bytes(new_yaml_bytes)
    after_blob = blobs.put(new_yaml_bytes)

    merged = _merge_result(store, proposal_id, {"new_run_id": job["run_id"], "job": "running"})
    store.update_proposal(
        proposal_id,
        before_blob=before_blob,
        after_blob=after_blob,
        result_json=json.dumps(merged),
        updated_at=_now(),
    )
    setup_done.set()  # signal on_complete that setup is complete

    return {"status": "running", "proposal_id": proposal_id, "new_run_id": job["run_id"]}


# ---------------------------------------------------------------------------
# Paid fix: task_instructions
# ---------------------------------------------------------------------------


def _apply_task_instructions(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    db_path: str,
    proposal_id: str,
    p: Any,
    cap: Optional[float],
) -> dict:
    """Apply a task_instructions proposal: edit task YAML instructions + launch a re-run."""
    import yaml
    from ezpz.core.task import Task
    from ezpz.ui.launch import launch

    if cap is None:
        return {"status": "needs_cap", "proposal_id": proposal_id}

    run = store.load_run(p.run_id)
    task_name = run.task_ref.partition("@")[0]
    task_path = Path(root) / "tasks" / f"{task_name}.yaml"

    if not task_path.exists():
        result = {"error": f"task file not found: {task_path}"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    current_bytes = task_path.read_bytes()
    task_data = yaml.safe_load(current_bytes)

    # Drift guard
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

    current_instructions = task_data.get("instructions")  # None if key absent
    expected_before = p.patch.get("before")
    if current_instructions != expected_before:
        result = {
            "error": (
                f"drift: task instructions are {current_instructions!r} "
                f"but patch expects {expected_before!r}"
            )
        }
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    # Build edited Task IN MEMORY
    new_task_data = dict(task_data)
    after_instructions = p.patch["after"]
    if after_instructions is None:
        new_task_data.pop("instructions", None)
    else:
        new_task_data["instructions"] = after_instructions
    new_task_data["version"] = bump["to"]

    edited_task = Task.model_validate(new_task_data)

    setup_done = threading.Event()
    callback = _make_on_complete(db_path, proposal_id, setup_done)

    job = launch(
        db_path, root, p.run_id,
        sample=0, cap=cap,
        task=edited_task,
        extra_env={"proposal_id": proposal_id},
        on_complete=callback,
    )

    if job["status"] == "busy":
        setup_done.set()
        return {"status": "busy", "proposal_id": proposal_id}

    if job["status"] == "refused":
        setup_done.set()
        merged = _merge_result(store, proposal_id, {"refused": {"estimate_usd": job.get("estimate_usd")}})
        store.update_proposal(
            proposal_id,
            result_json=json.dumps(merged),
            updated_at=_now(),
        )
        return {
            "status": "refused",
            "proposal_id": proposal_id,
            "estimate_usd": job.get("estimate_usd"),
        }

    if job["status"] == "error":
        setup_done.set()
        merged = _merge_result(store, proposal_id, {"error": job.get("error")})
        store.update_proposal(
            proposal_id,
            result_json=json.dumps(merged),
            updated_at=_now(),
        )
        return {"status": "error", "proposal_id": proposal_id, "error": job.get("error")}

    if job["status"] != "running":
        # Unanticipated launch status: never raise, never write to disk, ledger untouched.
        setup_done.set()
        return {
            "status": "error",
            "proposal_id": proposal_id,
            "error": f"unexpected launch status: {job['status']}",
        }

    # status == "running" — NOW write the YAML to disk and snapshot
    new_yaml_bytes = yaml.safe_dump(new_task_data, sort_keys=False).encode()
    before_blob = blobs.put(current_bytes)
    task_path.write_bytes(new_yaml_bytes)
    after_blob = blobs.put(new_yaml_bytes)

    merged = _merge_result(store, proposal_id, {"new_run_id": job["run_id"], "job": "running"})
    store.update_proposal(
        proposal_id,
        before_blob=before_blob,
        after_blob=after_blob,
        result_json=json.dumps(merged),
        updated_at=_now(),
    )
    setup_done.set()

    return {"status": "running", "proposal_id": proposal_id, "new_run_id": job["run_id"]}


# ---------------------------------------------------------------------------
# Paid fix: pipeline_prompt
# ---------------------------------------------------------------------------


def _apply_pipeline_prompt(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    db_path: str,
    proposal_id: str,
    p: Any,
    cap: Optional[float],
) -> dict:
    """Apply a pipeline_prompt proposal: launch with pipeline_overrides; no disk artifact."""
    from ezpz.ui.launch import launch

    if cap is None:
        return {"status": "needs_cap", "proposal_id": proposal_id}

    pipeline_id = p.patch["pipeline_id"]
    run = store.load_run(p.run_id)

    # Drift guard: pipeline_id must be a config_hash of the source run
    source_hashes = {pc.config_hash for pc in run.pipelines}
    if pipeline_id not in source_hashes:
        result = {
            "error": (
                f"drift: pipeline '{pipeline_id}' is not a config_hash "
                f"of run '{p.run_id}'"
            )
        }
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    config_patch = p.patch["config_patch"]

    setup_done = threading.Event()
    callback = _make_on_complete(db_path, proposal_id, setup_done)

    job = launch(
        db_path, root, p.run_id,
        sample=0, cap=cap,
        pipeline_overrides={pipeline_id: config_patch},
        only_pipeline=pipeline_id,
        extra_env={"proposal_id": proposal_id},
        on_complete=callback,
    )

    if job["status"] == "busy":
        setup_done.set()
        return {"status": "busy", "proposal_id": proposal_id}

    if job["status"] == "refused":
        setup_done.set()
        merged = _merge_result(store, proposal_id, {"refused": {"estimate_usd": job.get("estimate_usd")}})
        store.update_proposal(
            proposal_id,
            result_json=json.dumps(merged),
            updated_at=_now(),
        )
        return {
            "status": "refused",
            "proposal_id": proposal_id,
            "estimate_usd": job.get("estimate_usd"),
        }

    if job["status"] == "error":
        setup_done.set()
        merged = _merge_result(store, proposal_id, {"error": job.get("error")})
        store.update_proposal(
            proposal_id,
            result_json=json.dumps(merged),
            updated_at=_now(),
        )
        return {"status": "error", "proposal_id": proposal_id, "error": job.get("error")}

    if job["status"] != "running":
        # Unanticipated launch status: never raise, ledger untouched.
        setup_done.set()
        return {
            "status": "error",
            "proposal_id": proposal_id,
            "error": f"unexpected launch status: {job['status']}",
        }

    # status == "running" — no disk artifact for pipeline_prompt (blobs stay NULL)
    merged = _merge_result(store, proposal_id, {"new_run_id": job["run_id"], "job": "running"})
    store.update_proposal(
        proposal_id,
        result_json=json.dumps(merged),
        updated_at=_now(),
    )
    setup_done.set()

    return {"status": "running", "proposal_id": proposal_id, "new_run_id": job["run_id"]}


# ---------------------------------------------------------------------------
# Public API: apply_proposal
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
    dict with ``status`` one of:
    ``"applied"`` | ``"running"`` | ``"refused"`` | ``"needs_cap"`` |
    ``"failed"`` | ``"busy"`` | ``"invalid_state"`` | ``"error"``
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

        if p.fix_type == "gt_correction":
            return _apply_gt_correction(store, blobs, root, proposal_id, p)

        if p.fix_type == "scorer_config":
            return _apply_scorer_config(store, blobs, root, proposal_id, p)

        if p.fix_type == "field_description":
            return _apply_field_description(store, blobs, root, db_path, proposal_id, p, cap)

        if p.fix_type == "task_instructions":
            return _apply_task_instructions(store, blobs, root, db_path, proposal_id, p, cap)

        if p.fix_type == "pipeline_prompt":
            return _apply_pipeline_prompt(store, blobs, root, db_path, proposal_id, p, cap)

        # Unknown fix type — should not reach here if ledger validation is correct
        result = {"error": f"unsupported fix_type '{p.fix_type}'"}
        set_status(store, proposal_id, "failed", result=result)
        return {"status": "failed", "proposal_id": proposal_id, **result}

    finally:
        _APPLY_LOCK.release()


# ---------------------------------------------------------------------------
# Public API: undo_proposal
# ---------------------------------------------------------------------------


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
    dict with ``status`` one of:
    ``"undone"`` | ``"failed_undo"`` | ``"busy"`` | ``"invalid_state"``
    """
    if not _APPLY_LOCK.acquire(blocking=False):
        return {"status": "busy", "proposal_id": proposal_id}

    try:
        p = get_proposal(store, proposal_id)

        if p.status == "approved":
            # Recovery path: paid YAML fix was launched but run was cancelled/server died.
            # Undo is only legal when before_blob is present (disk was mutated by apply).
            if not p.before_blob:
                return {
                    "status": "invalid_state",
                    "proposal_id": proposal_id,
                    "error": (
                        "proposal status is 'approved' with no before_blob; "
                        "undo requires disk mutation (before_blob present)"
                    ),
                }
            # Fall through to the fix-type dispatchers below; they handle both statuses.
        elif p.status != "applied":
            return {
                "status": "invalid_state",
                "proposal_id": proposal_id,
                "error": (
                    f"proposal status is '{p.status}'; "
                    "undo requires 'applied' or 'approved' (with before_blob)"
                ),
            }

        if p.fix_type == "gt_correction":
            return _undo_gt_correction(store, blobs, root, proposal_id, p)

        if p.fix_type == "scorer_config":
            return _undo_scorer_config(store, blobs, root, proposal_id, p)

        if p.fix_type in ("field_description", "task_instructions"):
            return _undo_yaml_fix(store, blobs, root, proposal_id, p)

        if p.fix_type == "pipeline_prompt":
            return _undo_pipeline_prompt(store, proposal_id, p)

        return {
            "status": "invalid_state",
            "proposal_id": proposal_id,
            "error": f"unrecognised fix_type '{p.fix_type}'",
        }

    finally:
        _APPLY_LOCK.release()


# ---------------------------------------------------------------------------
# Undo helpers: free fixes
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
        try:
            restored_bytes = blobs.get(p.before_blob)
        except KeyError:
            return {
                "status": "failed_undo",
                "proposal_id": proposal_id,
                "error": f"snapshot blob missing: {p.before_blob}",
            }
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
    try:
        restored_bytes = blobs.get(p.before_blob)
    except KeyError:
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": f"snapshot blob missing: {p.before_blob}",
        }
    task_path.write_bytes(restored_bytes)

    # Rescore with the restored YAML as override (pinned task row is still the original)
    cache = RawResponseCache(store, blobs)
    scoring_task = resolve_task(root, run.task_ref)
    delta = rescore_run(store, cache, p.run_id, task_override=scoring_task)

    set_status(store, proposal_id, "undone", result={"delta": delta})
    return {"status": "undone", "proposal_id": proposal_id, "delta": delta}


# ---------------------------------------------------------------------------
# Undo helpers: paid fixes
# ---------------------------------------------------------------------------


def _undo_yaml_fix(
    store: SqliteStore,
    blobs: BlobStore,
    root: str,
    proposal_id: str,
    p: Any,
) -> dict:
    """Undo a field_description or task_instructions fix: restore YAML from blob.

    Drift guard: current YAML version == bump_version.to (what apply wrote).
    No rescore. Derived run stays as an immutable record.
    """
    import yaml

    if p.before_blob is None:
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": "before_blob is None; cannot restore task YAML",
        }

    run = store.load_run(p.run_id)
    task_name = run.task_ref.partition("@")[0]
    task_path = Path(root) / "tasks" / f"{task_name}.yaml"

    if not task_path.exists():
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": f"task file not found: {task_path}",
        }

    # Drift guard: version must still be what apply wrote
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

    # Restore YAML byte-identical from before_blob
    try:
        restored_bytes = blobs.get(p.before_blob)
    except KeyError:
        return {
            "status": "failed_undo",
            "proposal_id": proposal_id,
            "error": f"snapshot blob missing: {p.before_blob}",
        }
    task_path.write_bytes(restored_bytes)

    new_run_id = (p.result or {}).get("new_run_id", "")
    if new_run_id:
        note = f"yaml restored; derived run {new_run_id} remains as an immutable record"
    else:
        note = "yaml restored; run never completed"
    set_status(store, proposal_id, "undone", result={"note": note})
    return {"status": "undone", "proposal_id": proposal_id, "note": note}


def _undo_pipeline_prompt(
    store: SqliteStore,
    proposal_id: str,
    p: Any,
) -> dict:
    """Undo a pipeline_prompt fix: nothing on disk to restore; legal transition to 'undone'."""
    new_run_id = (p.result or {}).get("new_run_id", "")
    note = f"no disk artifact; derived run {new_run_id} remains as an immutable record"
    set_status(store, proposal_id, "undone", result={"note": note})
    return {"status": "undone", "proposal_id": proposal_id, "note": note}
