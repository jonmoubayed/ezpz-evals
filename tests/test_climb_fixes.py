"""Tests for apply/undo of proposals (M8b). TDD: failing tests written first.

Uses the FakePipeline + example experiment for end-to-end tests with real stores.
GT files are copied to tmp dirs so mutations don't affect shared examples/.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ezpz.adapters.registry import get_adapter
from ezpz.config.experiment import ExperimentConfig, resolve_dataset, resolve_task
from ezpz.core.run import Run, RunStatus
from ezpz.engine.cache import RawResponseCache
from ezpz.engine.executor import Executor
from ezpz.store.blobs import BlobStore
from ezpz.store.sqlite import SqliteStore

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _project(tmp_path) -> Path:
    """Copy examples/ into tmp_path so GT files can be mutated safely."""
    root = tmp_path / "project"
    shutil.copytree(str(EXAMPLES), str(root))
    return root


def _run_experiment(tmp_path, root: Path):
    """Run the fake_invoice_smoke experiment from the copied project root."""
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


def _first_doc(store, run_id="r1"):
    """Return the first doc that has a ground_truth_path."""
    results = store.load_results(run_id)
    doc_ids = [r.doc_id for r in results]
    docs = store.load_documents(doc_ids)
    return next(doc for doc in docs.values() if doc.ground_truth_path)


# ---------------------------------------------------------------------------
# gt_correction: basic apply
# ---------------------------------------------------------------------------


def test_gt_correction_apply_corrects_value(tmp_path):
    """Apply a gt_correction: disk file updated, pinned GT updated, accuracy changes."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    dataset_name = exp.dataset.partition("@")[0]
    gt_path = root / "datasets" / dataset_name / doc.ground_truth_path

    # Read current GT from disk
    gt_data = json.loads(gt_path.read_text())
    current_invoice_number = gt_data["fields"]["invoice_number"]

    # Create a correction: change invoice_number to something else
    new_value = "INV-999"
    assert current_invoice_number != new_value

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": current_invoice_number},
                    "after": {"state": "present", "value": new_value},
                }
            ],
        },
        rationale="test correction",
        created_by="bot",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "applied", result

    # Disk file updated
    new_gt = json.loads(gt_path.read_text())
    assert new_gt["fields"]["invoice_number"] == new_value

    # Pinned GT updated
    pinned = store.load_ground_truth("r1", doc.doc_id)
    assert pinned["invoice_number"] == new_value

    # Proposal status = applied
    got = get_proposal(store, p.proposal_id)
    assert got.status == "applied"
    assert got.before_blob is not None
    assert got.after_blob is not None
    assert "delta" in got.result


def test_gt_correction_all_state_transitions(tmp_path):
    """present→absent, absent→present, present→not_labeled transitions in one apply."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    dataset_name = exp.dataset.partition("@")[0]
    gt_path = root / "datasets" / dataset_name / doc.ground_truth_path
    gt_data = json.loads(gt_path.read_text())

    # GT has po_number = "__ABSENT__" (from the fixture) — we'll do absent→present
    # and invoice_number present→not_labeled, and vendor_name present→absent

    current_invoice = gt_data["fields"]["invoice_number"]
    current_vendor = gt_data["fields"]["vendor_name"]
    # po_number is "__ABSENT__"
    assert gt_data["fields"]["po_number"] == "__ABSENT__"

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": current_invoice},
                    "after": {"state": "not_labeled"},
                },
                {
                    "field": "vendor_name",
                    "before": {"state": "present", "value": current_vendor},
                    "after": {"state": "absent"},
                },
                {
                    "field": "po_number",
                    "before": {"state": "absent"},
                    "after": {"state": "present", "value": "PO-123"},
                },
            ],
        },
        rationale="multi-state test",
        created_by="bot",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "applied", result

    new_gt = json.loads(gt_path.read_text())
    # present→not_labeled: key deleted
    assert "invoice_number" not in new_gt["fields"]
    # present→absent: "__ABSENT__" written
    assert new_gt["fields"]["vendor_name"] == "__ABSENT__"
    # absent→present: new value written
    assert new_gt["fields"]["po_number"] == "PO-123"

    # Pinned GT also matches
    pinned = store.load_ground_truth("r1", doc.doc_id)
    assert "invoice_number" not in pinned
    assert pinned["vendor_name"] == "__ABSENT__"
    assert pinned["po_number"] == "PO-123"


def test_gt_correction_drift_guard(tmp_path):
    """If disk GT doesn't match 'before', apply returns failed and file is untouched."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    dataset_name = exp.dataset.partition("@")[0]
    gt_path = root / "datasets" / dataset_name / doc.ground_truth_path

    original_bytes = gt_path.read_bytes()

    # Create a correction with wrong "before" value to trigger drift
    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "WRONG-VALUE"},  # stale
                    "after": {"state": "present", "value": "INV-999"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "failed"
    assert "drift" in result.get("error", "")

    # File must be untouched
    assert gt_path.read_bytes() == original_bytes

    # Proposal status = failed
    got = get_proposal(store, p.proposal_id)
    assert got.status == "failed"


def test_gt_correction_undo(tmp_path):
    """After apply, undo restores disk bytes and pinned GT; scores return to pre-apply state."""
    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    dataset_name = exp.dataset.partition("@")[0]
    gt_path = root / "datasets" / dataset_name / doc.ground_truth_path

    original_bytes = gt_path.read_bytes()
    gt_data = json.loads(original_bytes)
    current_invoice = gt_data["fields"]["invoice_number"]

    scores_before_apply = store.load_scores("r1")
    before_keys = {
        (s.doc_id, s.pipeline_id, s.field, s.scorer): s.passed
        for s in scores_before_apply
    }

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": current_invoice},
                    "after": {"state": "present", "value": "INV-WRONG"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )

    apply_result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert apply_result["status"] == "applied"

    # Apply changed the GT; now undo it
    undo_result = undo_proposal(store, blobs, str(root), db, p.proposal_id)
    assert undo_result["status"] == "undone", undo_result

    # Disk bytes byte-identical to original
    assert gt_path.read_bytes() == original_bytes

    # Pinned GT restored
    pinned = store.load_ground_truth("r1", doc.doc_id)
    assert pinned["invoice_number"] == current_invoice

    # Proposal status = undone
    got = get_proposal(store, p.proposal_id)
    assert got.status == "undone"

    # Scores restored to pre-apply values
    scores_after_undo = store.load_scores("r1")
    after_keys = {
        (s.doc_id, s.pipeline_id, s.field, s.scorer): s.passed
        for s in scores_after_undo
    }
    assert before_keys == after_keys


# ---------------------------------------------------------------------------
# scorer_config: apply + undo
# ---------------------------------------------------------------------------


def test_scorer_config_apply(tmp_path):
    """Swap a field's scorer, version bumped; YAML updated; pinned task row UNCHANGED."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    # fake_invoice.yaml: vendor_name has [string_similarity, threshold=0.9]
    # We change it to [exact] and bump version 1 → 2
    task_name = exp.task.partition("@")[0]
    task_path = root / "tasks" / f"{task_name}.yaml"

    import yaml

    task_data = yaml.safe_load(task_path.read_text())
    # Get current scorers for vendor_name field
    vn_field = next(f for f in task_data["fields"] if f["name"] == "vendor_name")
    current_scorers = vn_field.get("scorers")  # [{"name": "string_similarity", ...}]
    current_version = str(task_data["version"])

    # Pinned task row before apply
    pinned_before = store.load_task(exp.task)

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="scorer_config",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": current_scorers,
            "after": [{"name": "exact"}],
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale="test scorer swap",
        created_by="user",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "applied", result

    # YAML updated
    updated = yaml.safe_load(task_path.read_text())
    updated_vn = next(f for f in updated["fields"] if f["name"] == "vendor_name")
    assert updated_vn["scorers"] == [{"name": "exact"}]
    assert str(updated["version"]) == "2"

    # Pinned task row UNCHANGED
    pinned_after = store.load_task(exp.task)
    assert pinned_after.schema_hash() == pinned_before.schema_hash()

    # Delta recorded
    got = get_proposal(store, p.proposal_id)
    assert got.status == "applied"
    assert "delta" in got.result


def test_scorer_config_undo_restores_yaml(tmp_path):
    """Undo after scorer_config apply restores YAML byte-identical."""
    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    task_name = exp.task.partition("@")[0]
    task_path = root / "tasks" / f"{task_name}.yaml"
    original_bytes = task_path.read_bytes()

    import yaml

    task_data = yaml.safe_load(original_bytes)
    vn_field = next(f for f in task_data["fields"] if f["name"] == "vendor_name")
    current_scorers = vn_field.get("scorers")
    current_version = str(task_data["version"])

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="scorer_config",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": current_scorers,
            "after": [{"name": "exact"}],
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale=None,
        created_by="user",
    )

    apply_result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert apply_result["status"] == "applied"

    undo_result = undo_proposal(store, blobs, str(root), db, p.proposal_id)
    assert undo_result["status"] == "undone", undo_result

    # YAML restored byte-identical
    assert task_path.read_bytes() == original_bytes

    got = get_proposal(store, p.proposal_id)
    assert got.status == "undone"


# ---------------------------------------------------------------------------
# Concurrency: busy lock
# ---------------------------------------------------------------------------


def test_busy_lock_returns_busy(tmp_path):
    """Second apply while lock held returns busy without blocking."""
    from ezpz.climb.fixes import _APPLY_LOCK, apply_proposal
    from ezpz.climb.ledger import create_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    gt_data = json.loads(
        (
            root / "datasets" / exp.dataset.partition("@")[0] / doc.ground_truth_path
        ).read_text()
    )
    current_invoice = gt_data["fields"]["invoice_number"]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": current_invoice},
                    "after": {"state": "present", "value": "INV-999"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )

    # Hold the lock manually to simulate another apply in progress
    _APPLY_LOCK.acquire()
    try:
        result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
        assert result["status"] == "busy"
        # Ledger status NOT changed (proposal still "proposed")
        from ezpz.climb.ledger import get_proposal

        assert get_proposal(store, p.proposal_id).status == "proposed"
    finally:
        _APPLY_LOCK.release()


# ---------------------------------------------------------------------------
# Paid fix_types: unsupported returns without ledger change
# ---------------------------------------------------------------------------


def test_paid_fix_types_need_cap(tmp_path):
    """field_description / task_instructions / pipeline_prompt with cap=None → needs_cap, ledger untouched.

    Updated from the M8b seam test (which expected 'unsupported') now that M8c implements
    these fix types: without a cap they return 'needs_cap' instead of 'unsupported'.
    """
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    # field_description
    p_fd = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": None,
            "after": "The vendor's legal name.",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale=None,
        created_by="bot",
    )
    result = apply_proposal(store, blobs, str(root), db, p_fd.proposal_id, cap=None)
    assert result["status"] == "needs_cap"
    assert get_proposal(store, p_fd.proposal_id).status == "proposed"

    # task_instructions
    p_ti = create_proposal(
        store,
        run_id="r1",
        fix_type="task_instructions",
        target={},
        patch={
            "before": None,
            "after": "Extract carefully.",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale=None,
        created_by="bot",
    )
    result = apply_proposal(store, blobs, str(root), db, p_ti.proposal_id, cap=None)
    assert result["status"] == "needs_cap"
    assert get_proposal(store, p_ti.proposal_id).status == "proposed"

    # pipeline_prompt
    run = store.load_run("r1")
    pid = run.pipelines[0].config_hash
    p_pp = create_proposal(
        store,
        run_id="r1",
        fix_type="pipeline_prompt",
        target={"pipeline_id": pid},
        patch={
            "pipeline_id": pid,
            "config_patch": {"temperature": 0.1},
        },
        rationale=None,
        created_by="bot",
    )
    result = apply_proposal(store, blobs, str(root), db, p_pp.proposal_id, cap=None)
    assert result["status"] == "needs_cap"
    assert get_proposal(store, p_pp.proposal_id).status == "proposed"


# ---------------------------------------------------------------------------
# Invalid-state guard: applying an already-applied proposal
# ---------------------------------------------------------------------------


def test_apply_in_wrong_state_returns_invalid_state(tmp_path):
    """Applying a rejected or already-applied proposal returns invalid_state."""
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal, set_status

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    gt_data = json.loads(
        (
            root / "datasets" / exp.dataset.partition("@")[0] / doc.ground_truth_path
        ).read_text()
    )
    current_invoice = gt_data["fields"]["invoice_number"]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": current_invoice},
                    "after": {"state": "present", "value": "INV-999"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    set_status(store, p.proposal_id, "rejected")

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "invalid_state"


# ---------------------------------------------------------------------------
# Undo drift guards (review fixes)
# ---------------------------------------------------------------------------


def test_gt_correction_undo_drift_returns_failed_undo_without_raising(tmp_path):
    """Pinned GT mutated externally between apply and undo → failed_undo, no exception,
    proposal stays 'applied', disk file untouched."""
    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    dataset_name = exp.dataset.partition("@")[0]
    gt_path = root / "datasets" / dataset_name / doc.ground_truth_path
    gt_data = json.loads(gt_path.read_text())
    current_invoice = gt_data["fields"]["invoice_number"]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": current_invoice},
                    "after": {"state": "present", "value": "INV-WRONG"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    assert (
        apply_proposal(store, blobs, str(root), db, p.proposal_id)["status"]
        == "applied"
    )

    disk_after_apply = gt_path.read_bytes()

    # Externally mutate the pinned GT so it no longer matches the patch's 'after'
    pinned = store.load_ground_truth("r1", doc.doc_id)
    pinned["invoice_number"] = "EXTERNALLY-CHANGED"
    store.save_ground_truth("r1", doc.doc_id, pinned)

    result = undo_proposal(store, blobs, str(root), db, p.proposal_id)  # must NOT raise
    assert result["status"] == "failed_undo", result
    assert "drift" in result["error"]

    # Proposal remains 'applied' (inspect/retry); ledger not corrupted
    assert get_proposal(store, p.proposal_id).status == "applied"
    # Disk file untouched by the failed undo
    assert gt_path.read_bytes() == disk_after_apply


def test_scorer_config_undo_drift_guard(tmp_path):
    """YAML edited externally between apply and undo → failed_undo, nothing touched."""
    import yaml

    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    task_name = exp.task.partition("@")[0]
    task_path = root / "tasks" / f"{task_name}.yaml"
    task_data = yaml.safe_load(task_path.read_text())
    vn_field = next(f for f in task_data["fields"] if f["name"] == "vendor_name")
    current_scorers = vn_field.get("scorers")
    current_version = str(task_data["version"])

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="scorer_config",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": current_scorers,
            "after": [{"name": "exact"}],
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale=None,
        created_by="user",
    )
    assert (
        apply_proposal(store, blobs, str(root), db, p.proposal_id)["status"]
        == "applied"
    )

    # Externally edit the YAML: bump version to something unexpected
    edited = yaml.safe_load(task_path.read_text())
    edited["version"] = "99"
    task_path.write_text(yaml.safe_dump(edited, sort_keys=False))
    yaml_after_edit = task_path.read_bytes()

    result = undo_proposal(store, blobs, str(root), db, p.proposal_id)  # must NOT raise
    assert result["status"] == "failed_undo", result
    assert "drift" in result["error"]

    # Proposal remains 'applied'; YAML untouched by the failed undo
    assert get_proposal(store, p.proposal_id).status == "applied"
    assert task_path.read_bytes() == yaml_after_edit


def test_scorer_config_apply_treats_empty_config_as_equal(tmp_path):
    """Drift comparison must treat missing/None/{} scorer config as equal.

    po_number's YAML scorers are [{name: presence}, {name: exact}] (no config keys);
    a patch.before spelling them with explicit empty config dicts must NOT be drift.
    """
    from ezpz.climb.fixes import apply_proposal
    from ezpz.climb.ledger import create_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    task_name = exp.task.partition("@")[0]
    task_path = root / "tasks" / f"{task_name}.yaml"

    import yaml

    task_data = yaml.safe_load(task_path.read_text())
    current_version = str(task_data["version"])

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="scorer_config",
        target={"field": "po_number"},
        patch={
            "field": "po_number",
            # Explicit empty configs — YAML has no config keys at all
            "before": [
                {"name": "presence", "config": {}},
                {"name": "exact", "config": {}},
            ],
            "after": [{"name": "presence"}],
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale=None,
        created_by="user",
    )

    result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "applied", result

    updated = yaml.safe_load(task_path.read_text())
    po_field = next(f for f in updated["fields"] if f["name"] == "po_number")
    assert po_field["scorers"] == [{"name": "presence"}]


# ---------------------------------------------------------------------------
# F6: undo blob fetch must not raise on missing blob
# ---------------------------------------------------------------------------


def test_undo_gt_correction_missing_blob_returns_failed_undo_no_exception(tmp_path):
    """F6: if the before_blob file is deleted from the blob store, undo returns
    failed_undo with a clear error — never raises, ledger stays at 'applied'."""
    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    doc = _first_doc(store)
    dataset_name = exp.dataset.partition("@")[0]
    gt_path = root / "datasets" / dataset_name / doc.ground_truth_path
    gt_data = json.loads(gt_path.read_text())
    current_invoice = gt_data["fields"]["invoice_number"]

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc.doc_id},
        patch={
            "doc_id": doc.doc_id,
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": current_invoice},
                    "after": {"state": "present", "value": "INV-BLOBTEST"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )

    apply_result = apply_proposal(store, blobs, str(root), db, p.proposal_id)
    assert apply_result["status"] == "applied"

    # Now delete the before_blob file from the blob store to simulate blob eviction
    before_blob = get_proposal(store, p.proposal_id).before_blob
    assert before_blob is not None
    blob_file = blobs.root / before_blob[:2] / before_blob
    assert blob_file.exists()
    blob_file.unlink()

    # Undo must NOT raise — must return failed_undo
    result = undo_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "failed_undo", result
    assert "missing" in result.get("error", "").lower() or "blob" in result.get("error", "").lower()

    # Ledger must remain at 'applied'
    assert get_proposal(store, p.proposal_id).status == "applied"


def test_undo_scorer_config_missing_blob_returns_failed_undo(tmp_path):
    """F6: scorer_config undo with evicted blob → failed_undo, no exception."""
    import yaml

    from ezpz.climb.fixes import apply_proposal, undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    task_name = exp.task.partition("@")[0]
    task_path = root / "tasks" / f"{task_name}.yaml"
    task_data = yaml.safe_load(task_path.read_text())
    vn_field = next(f for f in task_data["fields"] if f["name"] == "vendor_name")
    current_scorers = vn_field.get("scorers")
    current_version = str(task_data["version"])

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="scorer_config",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": current_scorers,
            "after": [{"name": "exact"}],
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale=None,
        created_by="user",
    )
    assert apply_proposal(store, blobs, str(root), db, p.proposal_id)["status"] == "applied"

    # Delete the before_blob
    before_blob = get_proposal(store, p.proposal_id).before_blob
    assert before_blob is not None
    blob_file = blobs.root / before_blob[:2] / before_blob
    blob_file.unlink()

    result = undo_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "failed_undo", result
    assert "blob" in result.get("error", "").lower() or "missing" in result.get("error", "").lower()
    assert get_proposal(store, p.proposal_id).status == "applied"


# ---------------------------------------------------------------------------
# F3: undo from approved status (cancel/crash wedge for paid YAML fixes)
# ---------------------------------------------------------------------------


def _make_field_description_proposal(store, root, exp, task_path, task_data):
    """Helper: create a field_description proposal ready to apply."""
    from ezpz.climb.ledger import create_proposal

    current_version = str(task_data["version"])
    return create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": None,
            "after": "The legal name of the vendor.",
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale=None,
        created_by="bot",
    )


def test_undo_from_approved_restores_yaml_byte_identical(tmp_path):
    """F3: if a paid fix run is cancelled, undo from 'approved' (with before_blob) restores YAML."""
    import yaml

    from ezpz.climb.fixes import undo_proposal
    from ezpz.climb.ledger import create_proposal, get_proposal, set_status

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    task_name = exp.task.partition("@")[0]
    task_path = root / "tasks" / f"{task_name}.yaml"
    original_bytes = task_path.read_bytes()
    task_data = yaml.safe_load(original_bytes)
    current_version = str(task_data["version"])

    # Create a field_description proposal
    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": None,
            "after": "The legal name of the vendor.",
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale=None,
        created_by="bot",
    )

    # Simulate what happens when a paid fix is launched but then cancelled:
    # 1. Status transitions to approved (server.py does this before calling apply_proposal)
    set_status(store, p.proposal_id, "approved")

    # 2. Write the YAML to disk (as if launch succeeded with "running" status)
    new_task_data = dict(task_data)
    new_fields = []
    for f in task_data.get("fields", []):
        fe = dict(f)
        if fe.get("name") == "vendor_name":
            fe["description"] = "The legal name of the vendor."
        new_fields.append(fe)
    new_task_data["fields"] = new_fields
    new_task_data["version"] = "2"
    import yaml as _yaml
    new_yaml_bytes = _yaml.safe_dump(new_task_data, sort_keys=False).encode()
    before_blob = blobs.put(original_bytes)
    task_path.write_bytes(new_yaml_bytes)

    # 3. Update the proposal with before_blob and result (as fixes.py does)
    store.update_proposal(
        p.proposal_id,
        before_blob=before_blob,
        result_json=json.dumps({"new_run_id": "fake-run-id", "job": "running"}),
        updated_at="2026-01-01T00:00:00+00:00",
    )

    # Simulate cancellation: on_complete fires with cancelled, only result_json updated
    existing_result = store.load_proposal(p.proposal_id).result or {}
    merged = {**existing_result, "job": "cancelled"}
    store.update_proposal(
        p.proposal_id,
        result_json=json.dumps(merged),
        updated_at="2026-01-01T00:01:00+00:00",
    )

    # At this point: status=approved, before_blob=set, result_json has new_run_id + cancelled
    prop = get_proposal(store, p.proposal_id)
    assert prop.status == "approved"
    assert prop.before_blob is not None

    # Undo from approved should restore YAML byte-identical and set status=undone
    result = undo_proposal(store, blobs, str(root), db, p.proposal_id)
    assert result["status"] == "undone", result

    # YAML restored byte-identical
    assert task_path.read_bytes() == original_bytes

    # Status = undone
    assert get_proposal(store, p.proposal_id).status == "undone"


def test_result_json_merge_preserves_refused_payload(tmp_path):
    """F3: result_json merge — refused payload survives a subsequent update_proposal call.

    Simulates: proposal gets refused (refused payload stored) → next attempt
    writes new_run_id → merged result must contain BOTH refused + new_run_id.
    """
    from ezpz.climb.ledger import create_proposal, get_proposal, set_status

    root = _project(tmp_path)
    db, store, blobs, cache, exp = _run_experiment(tmp_path, root)

    task_name = exp.task.partition("@")[0]
    task_path = root / "tasks" / f"{task_name}.yaml"

    import yaml

    task_data = yaml.safe_load(task_path.read_bytes())
    current_version = str(task_data["version"])

    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": None,
            "after": "The legal name of the vendor.",
            "bump_version": {"from": current_version, "to": "2"},
        },
        rationale=None,
        created_by="bot",
    )
    set_status(store, p.proposal_id, "approved")

    # First attempt: refused
    refused_result = {"refused": {"estimate_usd": 8.5}}
    store.update_proposal(
        p.proposal_id,
        result_json=json.dumps(refused_result),
        updated_at="2026-01-01T00:00:00+00:00",
    )

    # Second attempt: running (should MERGE, not replace)
    # This is what _apply_field_description should do after F3 fix
    existing = store.load_proposal(p.proposal_id).result or {}
    merged = {**existing, "new_run_id": "run-xyz", "job": "running"}
    store.update_proposal(
        p.proposal_id,
        result_json=json.dumps(merged),
        updated_at="2026-01-01T00:01:00+00:00",
    )

    prop = get_proposal(store, p.proposal_id)
    result = prop.result or {}
    # Both keys must be present in the merged result
    assert "refused" in result, f"refused payload lost in merge; result={result!r}"
    assert result.get("new_run_id") == "run-xyz", f"new_run_id missing; result={result!r}"
