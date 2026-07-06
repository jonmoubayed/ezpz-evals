"""Tests for M8c: generalized launch, paid apply path, climb history, version-bug fix.

TDD: tests written FIRST (RED), then implementation makes them GREEN.
"""

from __future__ import annotations

import shutil
import time
import threading
from pathlib import Path

import pytest
import yaml

from ezpz.adapters.registry import get_adapter
from ezpz.config.experiment import ExperimentConfig, resolve_dataset, resolve_task
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.engine.cache import RawResponseCache
from ezpz.engine.executor import Executor
from ezpz.store.blobs import BlobStore
from ezpz.store.sqlite import SqliteStore
from ezpz.ui import launch as L

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
ROOT = str(EXAMPLES)


# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------


def _project(tmp_path) -> Path:
    """Copy examples/ into tmp_path so task YAML / GT files can be mutated safely."""
    root = tmp_path / "project"
    shutil.copytree(str(EXAMPLES), str(root))
    return root


def _run_experiment(tmp_path, root: Path, run_id: str = "r1") -> tuple:
    db = str(tmp_path / "db.sqlite")
    store = SqliteStore(db)
    store.init_db()
    blobs = BlobStore(str(tmp_path / "blobs"))
    cache = RawResponseCache(store, blobs)
    exp = ExperimentConfig.load_yaml(str(root / "experiments" / "fake_invoice_smoke.yaml"))
    dataset = resolve_dataset(str(root), exp.dataset)
    task = resolve_task(str(root), exp.task)
    pipelines = [get_adapter(p.adapter)(p) for p in exp.pipelines]
    run = Run(
        run_id=run_id, dataset_ref=exp.dataset, task_ref=exp.task,
        pipelines=exp.pipelines, scorers=exp.scorers, options=exp.options,
        status=RunStatus.RUNNING,
    )
    Executor(store, cache).run(run, dataset, task, pipelines, exp.scorers)
    return db, store, blobs, cache, exp


def _wait(run_id: str, timeout: float = 20.0) -> dict:
    """Poll job_status until terminal."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = L.job_status(run_id)
        if job["status"] not in ("running", "starting"):
            return job
        time.sleep(0.05)
    return L.job_status(run_id)


# ---------------------------------------------------------------------------
# Deliverable 1: deep_merge semantics
# ---------------------------------------------------------------------------


def test_deep_merge_nested():
    from ezpz.ui.launch import _deep_merge

    base = {"a": 1, "b": {"c": 2, "d": 3}, "e": [1, 2]}
    patch = {"b": {"c": 99, "new": "x"}, "e": [3, 4]}
    result = _deep_merge(base, patch)
    assert result == {"a": 1, "b": {"c": 99, "d": 3, "new": "x"}, "e": [3, 4]}


def test_deep_merge_none_deletes():
    from ezpz.ui.launch import _deep_merge

    base = {"a": 1, "b": {"c": 2, "d": 3}}
    patch = {"b": {"d": None}, "a": None}
    result = _deep_merge(base, patch)
    assert result == {"b": {"c": 2}}


def test_deep_merge_scalar_replace():
    from ezpz.ui.launch import _deep_merge

    base = {"prompt": "old", "model": "v1"}
    patch = {"prompt": "new"}
    result = _deep_merge(base, patch)
    assert result == {"prompt": "new", "model": "v1"}


# ---------------------------------------------------------------------------
# Deliverable 1: launch() new kwargs — override/only_pipeline/task/env/callback
# ---------------------------------------------------------------------------


def test_override_new_config_hash_for_mutated_pipeline(tmp_path):
    """Mutated pipeline gets a NEW config_hash; unmutated pipeline keeps its original hash."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    old_hashes = {pc.config_hash for pc in src.pipelines}
    # Pick the first pipeline and give it a config override
    target_pc = src.pipelines[0]
    override = {target_pc.config_hash: {"_test_marker": "mutated"}}

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0,
                   pipeline_overrides=override)
    assert job["status"] == "running", job
    done = _wait(job["run_id"])
    assert done["status"] == "complete", done

    new_run = store.load_run(job["run_id"])
    new_hashes = {pc.config_hash for pc in new_run.pipelines}
    # The mutated pipeline has a new hash; the overall set changed
    assert new_hashes != old_hashes
    # But the untouched pipeline keeps its hash
    if len(src.pipelines) > 1:
        untouched = src.pipelines[1].config_hash
        assert untouched in new_hashes


def test_only_pipeline_filters(tmp_path):
    """only_pipeline keeps exactly one pipeline in the new run."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    assert len(src.pipelines) >= 2  # smoke exp has 2 pipelines
    target_hash = src.pipelines[0].config_hash

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0,
                   only_pipeline=target_hash)
    assert job["status"] == "running", job
    done = _wait(job["run_id"])
    assert done["status"] == "complete", done

    new_run = store.load_run(job["run_id"])
    assert len(new_run.pipelines) == 1
    # The kept pipeline's config matches the source (no override, so same adapter+config)
    assert new_run.pipelines[0].adapter == src.pipelines[0].adapter


def test_unknown_override_hash_returns_error_no_run(tmp_path):
    """Unknown override hash → error dict, no run row created."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    before_count = len(store.list_runs())
    job = L.launch(db, str(root), "r1", sample=0, cap=10.0,
                   pipeline_overrides={"deadbeef0000dead": {"x": 1}})
    assert job["status"] == "error"
    assert "unknown pipeline" in job["error"]
    assert len(store.list_runs()) == before_count  # no new run


def test_unknown_only_pipeline_returns_error(tmp_path):
    """unknown only_pipeline hash → error, no run."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    before_count = len(store.list_runs())
    job = L.launch(db, str(root), "r1", sample=0, cap=10.0,
                   only_pipeline="deadbeef0000dead")
    assert job["status"] == "error"
    assert "unknown pipeline" in job["error"]
    assert len(store.list_runs()) == before_count


def test_extra_env_set_on_new_run(tmp_path):
    """extra_env is merged into new run's env."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0,
                   extra_env={"proposal_id": "test_prop_001", "custom_key": "v1"})
    assert job["status"] == "running", job
    _wait(job["run_id"])

    new_run = store.load_run(job["run_id"])
    assert new_run.env.get("proposal_id") == "test_prop_001"
    assert new_run.env.get("custom_key") == "v1"
    assert new_run.env.get("launched_from") == "r1"


def test_extra_env_cannot_clobber_builtins(tmp_path):
    """extra_env must not overwrite the built-in env keys (python, launched_from)."""
    import platform

    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0,
                   extra_env={"launched_from": "EVIL", "python": "0.0",
                              "proposal_id": "still_works"})
    assert job["status"] == "running", job
    _wait(job["run_id"])

    new_run = store.load_run(job["run_id"])
    assert new_run.env.get("launched_from") == "r1"          # built-in wins
    assert new_run.env.get("python") == platform.python_version()  # built-in wins
    assert new_run.env.get("proposal_id") == "still_works"   # non-builtin passes through


def test_task_ref_derived_from_resolved_task(tmp_path):
    """New run's task_ref comes from the resolved task (name@version), not from src.task_ref."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    # Tamper: give the source run a WRONG task_ref (stale version)
    src = store.load_run("r1")
    stale_run = src.model_copy(update={"run_id": "stale", "task_ref": "fake_invoice@STALE"})
    store.save_run(stale_run)

    job = L.launch(db, str(root), "stale", sample=0, cap=10.0)
    assert job["status"] == "running", job
    _wait(job["run_id"])

    new_run = store.load_run(job["run_id"])
    # Should derive from YAML (version "1"), not from stale "STALE"
    task = resolve_task(str(root), "fake_invoice@1")
    assert new_run.task_ref == f"{task.name}@{task.version}"


def test_over_cap_refusal_no_run_created(tmp_path):
    """Over-cap with a forced nonzero prior → refused; no run row in DB."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    # Create a pricey source run
    pricey = Run(
        run_id="pricey2", dataset_ref="fake_invoices_v1@1", task_ref="fake_invoice@1",
        pipelines=[PipelineConfig(adapter="fake", config={"label": "p", "cost_prior_usd": 99.0})],
        scorers=store.load_run("r1").scorers, status=RunStatus.COMPLETE,
    )
    store.save_run(pricey)

    before_count = len(store.list_runs())
    job = L.launch(db, str(root), "pricey2", sample=0, cap=0.01)
    assert job["status"] == "refused"
    assert job["estimate_usd"] >= 99.0
    assert len(store.list_runs()) == before_count  # no new run


def test_on_complete_fires_with_terminal_job(tmp_path):
    """on_complete is called in the worker thread with the final job dict."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    received: list[dict] = []
    lock = threading.Lock()

    def callback(job: dict) -> None:
        with lock:
            received.append(dict(job))

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0, on_complete=callback)
    assert job["status"] == "running", job
    done = _wait(job["run_id"])
    assert done["status"] == "complete", done

    # Wait a bit for callback to fire
    deadline = time.time() + 10.0
    while time.time() < deadline:
        with lock:
            if received:
                break
        time.sleep(0.05)

    with lock:
        assert len(received) == 1
        assert received[0]["status"] in ("complete", "cancelled", "failed")
        assert received[0]["run_id"] == job["run_id"]


def test_callback_exception_does_not_break_job(tmp_path):
    """A callback that raises must not corrupt job state; callback_error appended to job dict."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    def bad_callback(job: dict) -> None:
        raise RuntimeError("intentional test failure")

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0, on_complete=bad_callback)
    assert job["status"] == "running", job
    done = _wait(job["run_id"])
    # Job should reach terminal state despite callback failure
    assert done["status"] in ("complete", "failed", "cancelled")

    # callback_error should be recorded in job dict
    deadline = time.time() + 5.0
    while time.time() < deadline:
        j = L.job_status(job["run_id"])
        if "callback_error" in j:
            break
        time.sleep(0.05)
    j = L.job_status(job["run_id"])
    assert "callback_error" in j, f"callback_error missing from {j}"
    assert "intentional" in j["callback_error"]


def test_provided_task_bypasses_resolve(tmp_path):
    """Providing task= bypasses disk resolution; new run uses provided task."""
    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    # Load task and bump version in memory only (don't write to disk)
    task_obj = resolve_task(str(root), "fake_invoice@1")
    modified_task = task_obj.model_copy(update={"version": "999_in_memory"})

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0, task=modified_task)
    assert job["status"] == "running", job
    _wait(job["run_id"])

    new_run = store.load_run(job["run_id"])
    assert new_run.task_ref == "fake_invoice@999_in_memory"


# ---------------------------------------------------------------------------
# Deliverable 2: paid apply — pipeline_prompt
# ---------------------------------------------------------------------------


def test_pipeline_prompt_apply_changes_only_target_pipeline(tmp_path):
    """pipeline_prompt: only the targeted pipeline gets a new config_hash."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    target_pc = src.pipelines[0]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="pipeline_prompt",
        target={"pipeline_id": target_pc.config_hash},
        patch={
            "pipeline_id": target_pc.config_hash,
            "config_patch": {"_prompt_v": "2"},
        },
        rationale="test prompt change",
        created_by="test",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    assert result["status"] == "running", result

    done = _wait(result["new_run_id"])
    assert done["status"] == "complete", done

    # Check new run: target pipeline has new hash; others unchanged
    new_run = store.load_run(result["new_run_id"])
    assert len(new_run.pipelines) == 1  # only_pipeline was applied
    new_hash = new_run.pipelines[0].config_hash
    assert new_hash != target_pc.config_hash  # new hash due to config_patch

    # Proposal status now "applied" (on_complete lands just after the run flips to
    # complete, so poll rather than assert immediately — matches the other apply tests).
    deadline = time.time() + 10.0
    while time.time() < deadline:
        updated = get_proposal(store, p.proposal_id)
        if updated.status == "applied":
            break
        time.sleep(0.1)
    assert updated.status == "applied"
    assert updated.result.get("new_run_id") == result["new_run_id"]

    # New run env has proposal_id
    new_run2 = store.load_run(result["new_run_id"])
    assert new_run2.env.get("proposal_id") == p.proposal_id


def test_pipeline_prompt_undo(tmp_path):
    """pipeline_prompt undo: proposal transitions to 'undone'; derived run untouched."""
    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    target_pc = src.pipelines[0]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="pipeline_prompt",
        target={"pipeline_id": target_pc.config_hash},
        patch={
            "pipeline_id": target_pc.config_hash,
            "config_patch": {"_prompt_v": "undo_test"},
        },
        rationale="undo test",
        created_by="test",
    )

    apply_result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    assert apply_result["status"] == "running"
    done = _wait(apply_result["new_run_id"])
    assert done["status"] == "complete"

    # Wait for proposal to be "applied"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        updated = get_proposal(store, p.proposal_id)
        if updated.status == "applied":
            break
        time.sleep(0.1)
    assert updated.status == "applied"

    # Undo
    undo_result = undo_proposal(store, blobs, str(root), db, p.proposal_id)
    assert undo_result["status"] == "undone"

    final = get_proposal(store, p.proposal_id)
    assert final.status == "undone"
    # Derived run is still in DB
    derived = store.load_run(apply_result["new_run_id"])
    assert derived is not None


def test_pipeline_prompt_apply_needs_cap(tmp_path):
    """pipeline_prompt with cap=None → needs_cap, ledger untouched."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    target_pc = src.pipelines[0]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="pipeline_prompt",
        target={"pipeline_id": target_pc.config_hash},
        patch={
            "pipeline_id": target_pc.config_hash,
            "config_patch": {"_test": "needs_cap"},
        },
        rationale="needs cap test",
        created_by="test",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=None)
    assert result["status"] == "needs_cap"

    # Ledger untouched
    unchanged = get_proposal(store, p.proposal_id)
    assert unchanged.status == "proposed"


def test_pipeline_prompt_refused_when_over_cap(tmp_path):
    """pipeline_prompt refused when estimate > cap; proposal status unchanged."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    # Mutate the source run's pipeline to have a large cost prior
    src = store.load_run("r1")
    target_pc = src.pipelines[0]
    pricey_pc = PipelineConfig(adapter="fake", config={**target_pc.config, "cost_prior_usd": 99.0})
    pricey_run = src.model_copy(update={"run_id": "pricey3", "pipelines": [pricey_pc]})
    store.save_run(pricey_run)

    p = create_proposal(
        store,
        run_id="pricey3",
        fix_type="pipeline_prompt",
        target={"pipeline_id": pricey_pc.config_hash},
        patch={
            "pipeline_id": pricey_pc.config_hash,
            "config_patch": {"_prompt_v": "refused"},
        },
        rationale="refused test",
        created_by="test",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=0.001)
    assert result["status"] == "refused"

    # Proposal status unchanged
    unchanged = get_proposal(store, p.proposal_id)
    assert unchanged.status == "proposed"
    # Result has refused payload
    assert unchanged.result is not None
    assert "refused" in unchanged.result


# ---------------------------------------------------------------------------
# Deliverable 2: paid apply — field_description
# ---------------------------------------------------------------------------


def test_field_description_apply_e2e(tmp_path):
    """field_description: YAML edited on disk, version bumped, proposal → applied."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    task_path = root / "tasks" / "fake_invoice.yaml"
    original_bytes = task_path.read_bytes()
    original_data = yaml.safe_load(original_bytes)
    assert str(original_data["version"]) == "1"

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "invoice_number"},
        patch={
            "field": "invoice_number",
            "before": None,  # no description currently
            "after": "The unique invoice identifier string",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale="add field description",
        created_by="test",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    assert result["status"] == "running", result
    new_run_id = result["new_run_id"]

    done = _wait(new_run_id)
    assert done["status"] == "complete", done

    # Wait for proposal to reach "applied"
    deadline = time.time() + 15.0
    while time.time() < deadline:
        updated = get_proposal(store, p.proposal_id)
        if updated.status == "applied":
            break
        time.sleep(0.1)

    updated = get_proposal(store, p.proposal_id)
    assert updated.status == "applied", f"status={updated.status}"
    assert updated.result.get("new_run_id") == new_run_id
    assert updated.result.get("job") == "complete"

    # YAML was edited: field description set, version bumped
    disk_data = yaml.safe_load(task_path.read_bytes())
    assert str(disk_data["version"]) == "2"
    inv_field = next(f for f in disk_data["fields"] if f["name"] == "invoice_number")
    assert inv_field.get("description") == "The unique invoice identifier string"

    # Blobs were saved
    assert updated.before_blob is not None
    assert updated.after_blob is not None
    restored = blobs.get(updated.before_blob)
    assert restored == original_bytes  # byte-exact restoration


def test_field_description_undo(tmp_path):
    """field_description undo: YAML byte-identical to before; proposal → undone; derived run intact."""
    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    task_path = root / "tasks" / "fake_invoice.yaml"
    original_bytes = task_path.read_bytes()

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "invoice_number"},
        patch={
            "field": "invoice_number",
            "before": None,
            "after": "Undo test description",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale="undo test",
        created_by="test",
    )

    apply_result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    assert apply_result["status"] == "running"
    _wait(apply_result["new_run_id"])

    deadline = time.time() + 15.0
    while time.time() < deadline:
        updated = get_proposal(store, p.proposal_id)
        if updated.status == "applied":
            break
        time.sleep(0.1)
    assert updated.status == "applied"

    # Undo
    undo_result = undo_proposal(store, blobs, str(root), db, p.proposal_id)
    assert undo_result["status"] == "undone", undo_result

    final = get_proposal(store, p.proposal_id)
    assert final.status == "undone"

    # YAML byte-identical to original
    restored_disk = task_path.read_bytes()
    assert restored_disk == original_bytes

    # Derived run still exists (immutable)
    derived_run = store.load_run(apply_result["new_run_id"])
    assert derived_run is not None

    # Undo note recorded
    assert "yaml restored" in final.result.get("note", "")


def test_field_description_refused(tmp_path):
    """field_description refused when estimate > cap; YAML untouched; proposal status unchanged."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    # Make source run have a pricey pipeline
    src = store.load_run("r1")
    pricey_pcs = [
        PipelineConfig(adapter="fake", config={**pc.config, "cost_prior_usd": 99.0})
        for pc in src.pipelines
    ]
    pricey_run = src.model_copy(update={"run_id": "priceyfd", "pipelines": pricey_pcs})
    store.save_run(pricey_run)

    task_path = root / "tasks" / "fake_invoice.yaml"
    original_bytes = task_path.read_bytes()

    p = create_proposal(
        store,
        run_id="priceyfd",
        fix_type="field_description",
        target={"field": "invoice_number"},
        patch={
            "field": "invoice_number",
            "before": None,
            "after": "Refused description",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale="refused test",
        created_by="test",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=0.001)
    assert result["status"] == "refused"

    # YAML untouched
    assert task_path.read_bytes() == original_bytes

    # Proposal status unchanged
    unchanged = get_proposal(store, p.proposal_id)
    assert unchanged.status == "proposed"
    assert unchanged.result is not None
    assert "refused" in unchanged.result


def test_field_description_needs_cap(tmp_path):
    """field_description with cap=None → needs_cap; ledger untouched."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "invoice_number"},
        patch={
            "field": "invoice_number",
            "before": None,
            "after": "Some description",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale="no cap",
        created_by="test",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=None)
    assert result["status"] == "needs_cap"

    unchanged = get_proposal(store, p.proposal_id)
    assert unchanged.status == "proposed"


def test_field_description_drift_guard(tmp_path):
    """field_description drift guard: fails if version doesn't match patch.before."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "invoice_number"},
        patch={
            "field": "invoice_number",
            "before": None,
            "after": "Some description",
            "bump_version": {"from": "999", "to": "1000"},  # wrong from version
        },
        rationale="drift test",
        created_by="test",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    assert result["status"] == "failed"
    assert "drift" in result.get("error", "").lower()


def test_field_description_unexpected_launch_status(tmp_path, monkeypatch):
    """An unanticipated launch status must not raise, stall, write YAML, or touch the ledger."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    task_path = root / "tasks" / "fake_invoice.yaml"
    original_bytes = task_path.read_bytes()

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "invoice_number"},
        patch={
            "field": "invoice_number",
            "before": None,
            "after": "Unexpected status test",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale="unexpected launch status",
        created_by="test",
    )

    def weird_launch(*args, **kwargs):
        return {"status": "starting", "run_id": "weird001"}

    monkeypatch.setattr("ezpz.ui.launch.launch", weird_launch)

    start = time.time()
    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    elapsed = time.time() - start

    assert result["status"] == "error"
    assert "unexpected launch status" in result["error"]
    assert elapsed < 5.0                                  # no 30s setup_done stall
    assert task_path.read_bytes() == original_bytes       # YAML untouched
    assert get_proposal(store, p.proposal_id).status == "proposed"  # ledger untouched


def test_pipeline_prompt_unexpected_launch_status(tmp_path, monkeypatch):
    """Same guard for pipeline_prompt: status dict, no raise, ledger untouched."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    target_pc = src.pipelines[0]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="pipeline_prompt",
        target={"pipeline_id": target_pc.config_hash},
        patch={
            "pipeline_id": target_pc.config_hash,
            "config_patch": {"_weird": "status"},
        },
        rationale="unexpected launch status",
        created_by="test",
    )

    monkeypatch.setattr("ezpz.ui.launch.launch",
                        lambda *a, **k: {"status": "starting", "run_id": "weird002"})

    start = time.time()
    result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    elapsed = time.time() - start

    assert result["status"] == "error"
    assert "unexpected launch status" in result["error"]
    assert elapsed < 5.0
    assert get_proposal(store, p.proposal_id).status == "proposed"


# ---------------------------------------------------------------------------
# Deliverable 3: climb_history
# ---------------------------------------------------------------------------


def test_climb_history_single_run(tmp_path):
    """Single run: chain of length 1; all fields present."""
    from ezpz.climb.history import climb_history

    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    hist = climb_history(store, "r1")
    assert "chain" in hist
    assert hist["scalar"] == "best_micro_accuracy"
    assert len(hist["chain"]) == 1

    entry = hist["chain"][0]
    assert entry["run_id"] == "r1"
    assert entry["launched_from"] is None
    assert entry["proposal_id"] is None
    assert isinstance(entry["summary"], dict)
    assert isinstance(entry["applied"], list)
    # open_triage is computed for the last (only) run
    assert entry["open_triage"] is not None


def test_climb_history_two_entry_chain(tmp_path):
    """After a re-run, chain has 2 entries ordered oldest→newest."""
    from ezpz.climb.history import climb_history

    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    job = L.launch(db, str(root), "r1", sample=0, cap=10.0)
    assert job["status"] == "running"
    _wait(job["run_id"])

    hist = climb_history(store, job["run_id"])
    assert len(hist["chain"]) == 2
    assert hist["chain"][0]["run_id"] == "r1"
    assert hist["chain"][1]["run_id"] == job["run_id"]
    assert hist["chain"][1]["launched_from"] == "r1"
    # open_triage only on last entry
    assert hist["chain"][0]["open_triage"] is None
    assert hist["chain"][1]["open_triage"] is not None


def test_climb_history_cycle_guard(tmp_path):
    """A cycle in launched_from must not hang the process."""
    from ezpz.climb.history import climb_history

    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    # Create a cycle: r2 launched_from r1, r1 (via mutation) points to r2
    r2 = src.model_copy(update={"run_id": "r2", "env": {**src.env, "launched_from": "r1"}})
    store.save_run(r2)
    # Artificially corrupt r1 to point to r2 (cycle)
    r1_bad = src.model_copy(update={"env": {**src.env, "launched_from": "r2"}})
    store.save_run(r1_bad)

    # Must not hang
    hist = climb_history(store, "r2")
    run_ids = [e["run_id"] for e in hist["chain"]]
    # Cycle guard: each run_id appears at most once
    assert len(run_ids) == len(set(run_ids))


def test_climb_history_proposal_id_on_derived_run(tmp_path):
    """pipeline_prompt apply → 2-entry chain; second entry has proposal_id set."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.history import climb_history
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, *_ = _run_experiment(tmp_path, root)

    src = store.load_run("r1")
    target_pc = src.pipelines[0]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="pipeline_prompt",
        target={"pipeline_id": target_pc.config_hash},
        patch={
            "pipeline_id": target_pc.config_hash,
            "config_patch": {"_history_test": "v1"},
        },
        rationale="history chain test",
        created_by="test",
    )

    apply_result = apply_proposal(store, blobs, str(root), db, p.proposal_id, cap=10.0)
    assert apply_result["status"] == "running"
    new_run_id = apply_result["new_run_id"]
    _wait(new_run_id)

    # Wait for "applied"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        updated = get_proposal(store, p.proposal_id)
        if updated.status == "applied":
            break
        time.sleep(0.1)

    hist = climb_history(store, new_run_id)
    assert len(hist["chain"]) >= 2, hist
    # Second entry (derived run) has proposal_id
    second = hist["chain"][1]
    assert second["run_id"] == new_run_id
    assert second["proposal_id"] == p.proposal_id


def test_climb_history_best_accuracy(tmp_path):
    """best_accuracy is max micro accuracy across pipelines (or None for empty run)."""
    from ezpz.climb.history import climb_history

    root = _project(tmp_path)
    db, store, *_ = _run_experiment(tmp_path, root)

    hist = climb_history(store, "r1")
    entry = hist["chain"][0]
    # The run has scores, so best_accuracy should be a float
    if entry["summary"]:
        assert entry["best_accuracy"] is not None
        assert isinstance(entry["best_accuracy"], float)


# ---------------------------------------------------------------------------
# Deliverable 4: save_task version guard
# ---------------------------------------------------------------------------


def test_save_task_same_content_is_idempotent(tmp_path):
    """Saving the same task twice is a silent no-op."""
    from ezpz.core.task import Task

    db = str(tmp_path / "idempotent.sqlite")
    store = SqliteStore(db)
    store.init_db()

    task = Task.load_yaml(str(REPO / "examples" / "tasks" / "fake_invoice.yaml"))
    store.save_task(task)
    store.save_task(task)  # should not raise


def test_save_task_different_content_raises(tmp_path):
    """Same name+version but different content raises ValueError with 'bump the task version'."""
    from ezpz.core.task import Task

    db = str(tmp_path / "guard.sqlite")
    store = SqliteStore(db)
    store.init_db()

    task = Task.load_yaml(str(REPO / "examples" / "tasks" / "fake_invoice.yaml"))
    store.save_task(task)

    # Same name+version, different instructions
    modified = task.model_copy(update={"instructions": "DIFFERENT INSTRUCTIONS"})
    with pytest.raises(ValueError, match="bump the task version"):
        store.save_task(modified)


# ---------------------------------------------------------------------------
# Deliverable 4: CLI run task_ref derived from resolved task
# ---------------------------------------------------------------------------


def test_cli_run_task_ref_matches_resolved(tmp_path):
    """Run's task_ref in DB matches resolved task name@version, not the stale experiment string.

    Verifies the cli/main.py fix: task_ref=f"{task.name}@{task.version}" not task_ref=exp.task.
    """
    import uuid
    import platform

    from ezpz.config.experiment import ExperimentConfig, resolve_dataset, resolve_task
    from ezpz.core.run import Run, RunStatus
    from ezpz.engine.cache import RawResponseCache
    from ezpz.engine.executor import Executor
    from ezpz.store.blobs import BlobStore
    from ezpz.store.sqlite import SqliteStore

    root = _project(tmp_path)
    db_path = str(tmp_path / "cli_test.sqlite")
    store = SqliteStore(db_path)
    store.init_db()

    # Simulate the CLI's task_ref derivation: YAML says "fake_invoice@WRONG" but resolved task
    # has version "1". The fix makes task_ref = f"{task.name}@{task.version}" = "fake_invoice@1".
    exp_task_ref = "fake_invoice@WRONG_VER"
    task_obj = resolve_task(str(root), exp_task_ref)  # resolves by name, ignores version string
    assert task_obj.version == "1"  # actual version from YAML

    # Before fix: task_ref would be exp_task_ref ("fake_invoice@WRONG_VER")
    # After fix: task_ref is f"{task.name}@{task.version}" ("fake_invoice@1")
    derived_task_ref = f"{task_obj.name}@{task_obj.version}"
    assert derived_task_ref == "fake_invoice@1"
    assert derived_task_ref != exp_task_ref  # confirms the fix matters

    # Run an experiment with the derived task_ref and verify it's stored correctly
    dataset = resolve_dataset(str(root), "fake_invoices_v1@1")
    blobs = BlobStore(str(tmp_path / "blobs"))
    cache = RawResponseCache(store, blobs)
    from ezpz.adapters.registry import get_adapter
    exp = ExperimentConfig.load_yaml(str(root / "experiments" / "fake_invoice_smoke.yaml"))
    pipelines = [get_adapter(p.adapter)(p) for p in exp.pipelines[:1]]
    run = Run(
        run_id=uuid.uuid4().hex[:12],
        dataset_ref="fake_invoices_v1@1",
        task_ref=derived_task_ref,  # using the CLI-fixed derivation
        pipelines=exp.pipelines[:1],
        scorers=exp.scorers,
        options=exp.options,
        env={"python": platform.python_version()},
        status=RunStatus.RUNNING,
    )
    Executor(store, cache).run(run, dataset, task_obj, pipelines, exp.scorers)

    stored_run = store.load_run(run.run_id)
    assert stored_run.task_ref == "fake_invoice@1"
    assert stored_run.task_ref != "fake_invoice@WRONG_VER"


def test_cli_run_end_to_end_stores_resolved_task_ref(tmp_path, monkeypatch):
    """`ezpz run` for real (Typer CliRunner, fake adapter, no network): when the experiment's
    task ref version differs from the task YAML's version, the stored run's task_ref is the
    RESOLVED name@version — not the stale experiment string."""
    import json as _json

    from typer.testing import CliRunner

    from ezpz.cli.main import app
    from ezpz.store.sqlite import SqliteStore

    root = _project(tmp_path)

    # Experiment ref says @WRONG_VER; the task YAML on disk says version "1".
    exp_path = root / "experiments" / "fake_invoice_smoke.yaml"
    exp_data = yaml.safe_load(exp_path.read_text())
    exp_data["task"] = "fake_invoice@WRONG_VER"
    stale_exp = root / "experiments" / "stale_task_ref.yaml"
    stale_exp.write_text(yaml.safe_dump(exp_data, sort_keys=False))

    # The CLI writes to .ezpz/ relative to cwd — run from inside the tmp project.
    monkeypatch.chdir(root)
    runner = CliRunner()
    result = runner.invoke(app, ["run", "experiments/stale_task_ref.yaml", "--json"])
    assert result.exit_code == 0, result.output

    payload = _json.loads(result.output.strip().splitlines()[-1])
    run_id = payload["run_id"]

    store = SqliteStore(str(root / ".ezpz" / "ezpz.sqlite"))
    stored_run = store.load_run(run_id)
    assert stored_run.task_ref == "fake_invoice@1"          # resolved identity
    assert stored_run.task_ref != "fake_invoice@WRONG_VER"  # not the stale ref
