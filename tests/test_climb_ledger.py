"""Tests for the proposals ledger (M8b). TDD: failing tests first, then implementation.

Covers:
- Proposal create/get/list round-trip through SQLite
- Filter by run_id and status
- Malformed patch rejection per fix_type
- Status transition validation
"""

from __future__ import annotations

import pytest

from ezpz.store.sqlite import SqliteStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _store(tmp_path) -> SqliteStore:
    s = SqliteStore(str(tmp_path / "db.sqlite"))
    s.init_db()
    return s


# ---------------------------------------------------------------------------
# Round-trip: create / get / list
# ---------------------------------------------------------------------------


def test_create_and_get_gt_correction(tmp_path):
    """create_proposal returns a Proposal with all fields; get_proposal retrieves it."""
    from ezpz.climb.ledger import Proposal, create_proposal, get_proposal

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="run1",
        fix_type="gt_correction",
        target={"doc_id": "doc1"},
        patch={
            "doc_id": "doc1",
            "changes": [
                {
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "INV-001"},
                    "after": {"state": "present", "value": "INV-002"},
                }
            ],
        },
        rationale="Pipelines agree on INV-002",
        created_by="bot",
    )
    assert isinstance(p, Proposal)
    assert len(p.proposal_id) == 12
    assert p.run_id == "run1"
    assert p.fix_type == "gt_correction"
    assert p.status == "proposed"
    assert p.created_by == "bot"
    assert p.created_at is not None

    got = get_proposal(store, p.proposal_id)
    assert got.proposal_id == p.proposal_id
    assert got.patch["doc_id"] == "doc1"
    assert got.target["doc_id"] == "doc1"


def test_get_proposal_missing_raises_key_error(tmp_path):
    from ezpz.climb.ledger import get_proposal

    store = _store(tmp_path)
    with pytest.raises(KeyError, match="nope"):
        get_proposal(store, "nope")


def test_list_proposals_empty(tmp_path):
    from ezpz.climb.ledger import list_proposals

    store = _store(tmp_path)
    assert list_proposals(store) == []


def test_list_proposals_filter_run_id(tmp_path):
    from ezpz.climb.ledger import create_proposal, list_proposals

    def _gt_patch(doc, field, b, a):
        return {
            "doc_id": doc,
            "changes": [
                {
                    "field": field,
                    "before": {"state": "present", "value": b},
                    "after": {"state": "present", "value": a},
                }
            ],
        }

    store = _store(tmp_path)
    create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": "d1"},
        patch=_gt_patch("d1", "f", "old", "new"),
        rationale=None,
        created_by="user",
    )
    create_proposal(
        store,
        run_id="r2",
        fix_type="gt_correction",
        target={"doc_id": "d2"},
        patch=_gt_patch("d2", "f", "a", "b"),
        rationale=None,
        created_by="user",
    )
    create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": "d3"},
        patch=_gt_patch("d3", "f", "x", "y"),
        rationale=None,
        created_by="bot",
    )

    r1_proposals = list_proposals(store, run_id="r1")
    assert len(r1_proposals) == 2
    assert all(p.run_id == "r1" for p in r1_proposals)

    r2_proposals = list_proposals(store, run_id="r2")
    assert len(r2_proposals) == 1


def test_list_proposals_filter_status(tmp_path):
    from ezpz.climb.ledger import create_proposal, list_proposals, set_status

    def _patch():
        return {
            "doc_id": "d1",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        }

    store = _store(tmp_path)
    p1 = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": "d1"},
        patch=_patch(),
        rationale=None,
        created_by="bot",
    )
    p2 = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": "d2"},
        patch={
            "doc_id": "d2",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "x"},
                    "after": {"state": "present", "value": "y"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )

    set_status(store, p1.proposal_id, "approved")

    proposed = list_proposals(store, status="proposed")
    assert len(proposed) == 1 and proposed[0].proposal_id == p2.proposal_id

    approved = list_proposals(store, status="approved")
    assert len(approved) == 1 and approved[0].proposal_id == p1.proposal_id


def test_create_proposal_with_triage_fields(tmp_path):
    from ezpz.climb.ledger import create_proposal, get_proposal

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": "d1"},
        patch={
            "doc_id": "d1",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        },
        rationale="test",
        created_by="bot",
        triage_id="abc123",
        triage_kind="consensus_vs_gt",
        evidence=[
            {
                "pipeline_id": "pid1",
                "gt_state": "present",
                "predicted": "b",
                "expected": "a",
            }
        ],
    )
    got = get_proposal(store, p.proposal_id)
    assert got.triage_id == "abc123"
    assert got.triage_kind == "consensus_vs_gt"
    assert len(got.evidence) == 1


def test_create_scorer_config_proposal(tmp_path):
    from ezpz.climb.ledger import create_proposal, get_proposal

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r1",
        fix_type="scorer_config",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": [{"name": "exact"}],
            "after": [{"name": "string_similarity", "config": {"threshold": 0.8}}],
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale=None,
        created_by="user",
    )
    got = get_proposal(store, p.proposal_id)
    assert got.fix_type == "scorer_config"
    assert got.patch["field"] == "vendor_name"


def test_create_field_description_proposal(tmp_path):
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r1",
        fix_type="field_description",
        target={"field": "vendor_name"},
        patch={
            "field": "vendor_name",
            "before": None,
            "after": "The vendor's legal name on the invoice.",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale=None,
        created_by="bot",
    )
    assert p.fix_type == "field_description"


def test_create_task_instructions_proposal(tmp_path):
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r1",
        fix_type="task_instructions",
        target={},
        patch={
            "before": None,
            "after": "Extract all fields carefully.",
            "bump_version": {"from": "1", "to": "2"},
        },
        rationale=None,
        created_by="user",
    )
    assert p.fix_type == "task_instructions"


def test_create_pipeline_prompt_proposal(tmp_path):
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r1",
        fix_type="pipeline_prompt",
        target={"pipeline_id": "ph1"},
        patch={
            "pipeline_id": "ph1",
            "config_patch": {"temperature": 0.2},
        },
        rationale=None,
        created_by="bot",
    )
    assert p.fix_type == "pipeline_prompt"


# ---------------------------------------------------------------------------
# Patch validation — malformed patches must be rejected with ValueError
# ---------------------------------------------------------------------------


def test_reject_unknown_fix_type(tmp_path):
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    with pytest.raises(ValueError, match="fix_type"):
        create_proposal(
            store,
            run_id="r1",
            fix_type="magic_fix",
            target={},
            patch={},
            rationale=None,
            created_by="bot",
        )


def test_reject_gt_correction_empty_changes(tmp_path):
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    with pytest.raises(ValueError, match="changes"):
        create_proposal(
            store,
            run_id="r1",
            fix_type="gt_correction",
            target={"doc_id": "d1"},
            patch={"doc_id": "d1", "changes": []},
            rationale=None,
            created_by="bot",
        )


def test_reject_gt_correction_value_on_absent(tmp_path):
    """GtState.value must not be set when state != 'present'."""
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    with pytest.raises(ValueError, match="value"):
        create_proposal(
            store,
            run_id="r1",
            fix_type="gt_correction",
            target={"doc_id": "d1"},
            patch={
                "doc_id": "d1",
                "changes": [
                    {
                        "field": "f",
                        "before": {"state": "present", "value": "x"},
                        "after": {"state": "absent", "value": "oops"},
                    }
                ],
            },
            rationale=None,
            created_by="bot",
        )


def test_reject_gt_correction_before_equals_after(tmp_path):
    """before == after per change is a no-op and must be rejected."""
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    with pytest.raises(ValueError, match="before.*after|no.op"):
        create_proposal(
            store,
            run_id="r1",
            fix_type="gt_correction",
            target={"doc_id": "d1"},
            patch={
                "doc_id": "d1",
                "changes": [
                    {
                        "field": "f",
                        "before": {"state": "present", "value": "x"},
                        "after": {"state": "present", "value": "x"},
                    }
                ],
            },
            rationale=None,
            created_by="bot",
        )


def test_reject_scorer_config_same_version(tmp_path):
    """bump_version.from == bump_version.to must be rejected."""
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    with pytest.raises(ValueError, match="bump_version|version"):
        create_proposal(
            store,
            run_id="r1",
            fix_type="scorer_config",
            target={"field": "f"},
            patch={
                "field": "f",
                "before": None,
                "after": [{"name": "exact"}],
                "bump_version": {"from": "1", "to": "1"},
            },
            rationale=None,
            created_by="bot",
        )


def test_reject_pipeline_prompt_empty_config_patch(tmp_path):
    from ezpz.climb.ledger import create_proposal

    store = _store(tmp_path)
    with pytest.raises(ValueError, match="config_patch"):
        create_proposal(
            store,
            run_id="r1",
            fix_type="pipeline_prompt",
            target={"pipeline_id": "ph1"},
            patch={
                "pipeline_id": "ph1",
                "config_patch": {},
            },
            rationale=None,
            created_by="bot",
        )


# ---------------------------------------------------------------------------
# Status transitions
# ---------------------------------------------------------------------------


def test_legal_transitions(tmp_path):
    """All legal status transitions succeed without raising."""
    from ezpz.climb.ledger import create_proposal, get_proposal, set_status

    _patch = {
        "doc_id": "d1",
        "changes": [
            {
                "field": "f",
                "before": {"state": "present", "value": "a"},
                "after": {"state": "present", "value": "b"},
            }
        ],
    }

    store = _store(tmp_path)

    # proposed → approved
    p = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d1"},
        patch=_patch,
        rationale=None,
        created_by="bot",
    )
    set_status(store, p.proposal_id, "approved")
    assert get_proposal(store, p.proposal_id).status == "approved"

    # approved → applied
    set_status(store, p.proposal_id, "applied", result={"delta": {}})
    assert get_proposal(store, p.proposal_id).status == "applied"

    # applied → undone
    set_status(store, p.proposal_id, "undone", result={"delta": {}})
    assert get_proposal(store, p.proposal_id).status == "undone"

    # proposed → rejected
    p2 = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d2"},
        patch={
            "doc_id": "d2",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    set_status(store, p2.proposal_id, "rejected")
    assert get_proposal(store, p2.proposal_id).status == "rejected"

    # proposed → applied directly (allowed)
    p3 = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d3"},
        patch={
            "doc_id": "d3",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    set_status(store, p3.proposal_id, "applied", result={"delta": {}})
    assert get_proposal(store, p3.proposal_id).status == "applied"

    # approved → rejected
    p4 = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d4"},
        patch={
            "doc_id": "d4",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    set_status(store, p4.proposal_id, "approved")
    set_status(store, p4.proposal_id, "rejected")
    assert get_proposal(store, p4.proposal_id).status == "rejected"

    # approved → failed
    p5 = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d5"},
        patch={
            "doc_id": "d5",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    set_status(store, p5.proposal_id, "approved")
    set_status(store, p5.proposal_id, "failed", result={"error": "boom"})
    assert get_proposal(store, p5.proposal_id).status == "failed"

    # proposed → failed directly
    p6 = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d6"},
        patch={
            "doc_id": "d6",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    set_status(store, p6.proposal_id, "failed", result={"error": "oops"})
    assert get_proposal(store, p6.proposal_id).status == "failed"


def test_illegal_transition_from_terminal(tmp_path):
    """Transitions from terminal states (rejected, undone) must raise ValueError."""
    from ezpz.climb.ledger import create_proposal, set_status

    _patch = {
        "doc_id": "d1",
        "changes": [
            {
                "field": "f",
                "before": {"state": "present", "value": "a"},
                "after": {"state": "present", "value": "b"},
            }
        ],
    }

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d1"},
        patch=_patch,
        rationale=None,
        created_by="bot",
    )
    set_status(store, p.proposal_id, "rejected")
    with pytest.raises(ValueError, match="terminal|rejected|transition"):
        set_status(store, p.proposal_id, "approved")


def test_illegal_transition_applied_to_approved(tmp_path):
    """Cannot go backward: applied → approved must raise ValueError."""
    from ezpz.climb.ledger import create_proposal, set_status

    _patch = {
        "doc_id": "d1",
        "changes": [
            {
                "field": "f",
                "before": {"state": "present", "value": "a"},
                "after": {"state": "present", "value": "b"},
            }
        ],
    }

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d1"},
        patch=_patch,
        rationale=None,
        created_by="bot",
    )
    set_status(store, p.proposal_id, "applied", result={"delta": {}})
    with pytest.raises(ValueError, match="transition"):
        set_status(store, p.proposal_id, "approved")


def test_set_status_updates_result_and_blobs(tmp_path):
    """set_status writes result, before_blob, after_blob when provided."""
    from ezpz.climb.ledger import create_proposal, get_proposal, set_status

    store = _store(tmp_path)
    p = create_proposal(
        store,
        run_id="r",
        fix_type="gt_correction",
        target={"doc_id": "d1"},
        patch={
            "doc_id": "d1",
            "changes": [
                {
                    "field": "f",
                    "before": {"state": "present", "value": "a"},
                    "after": {"state": "present", "value": "b"},
                }
            ],
        },
        rationale=None,
        created_by="bot",
    )
    set_status(
        store,
        p.proposal_id,
        "applied",
        result={"delta": {"n_rescored": 2}},
        before_blob="aabbcc",
        after_blob="ddeeff",
    )
    got = get_proposal(store, p.proposal_id)
    assert got.status == "applied"
    assert got.result == {"delta": {"n_rescored": 2}}
    assert got.before_blob == "aabbcc"
    assert got.after_blob == "ddeeff"
