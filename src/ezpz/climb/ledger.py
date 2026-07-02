"""Proposals ledger for the hill-climbing feature (M8b).

Provides an audit-logged, status-tracked table of proposed fixes to GT files, scorer
configs, field descriptions, task instructions, and pipeline prompts.  Patch validation
happens at creation time so downstream consumers never see a malformed patch shape.

Status state machine
--------------------
proposed → approved | rejected | applied | failed
approved → applied | rejected | failed
applied  → undone
Terminal states (no further transitions): rejected, undone

Only free fix types (gt_correction, scorer_config) are applied in this milestone;
the others return "unsupported" from fixes.py (M8c seam).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, model_validator


# ---------------------------------------------------------------------------
# GtState — the three-valued GT state for patch validation
# ---------------------------------------------------------------------------


class GtState(BaseModel):
    state: Literal["present", "absent", "not_labeled"]
    value: Optional[Any] = None

    @model_validator(mode="after")
    def _no_value_on_non_present(self) -> "GtState":
        if self.state != "present" and self.value is not None:
            raise ValueError(
                f"GtState.value must not be set when state='{self.state}' "
                "(only 'present' states carry a value)"
            )
        return self


# ---------------------------------------------------------------------------
# ScorerRefDict — lightweight dict shape (mirrors ScorerRef in core/task.py)
# ---------------------------------------------------------------------------


class ScorerRefDict(BaseModel):
    name: str
    config: Optional[dict] = None


# ---------------------------------------------------------------------------
# BumpVersion — version bump for scorer_config / field_description / task_instructions
# ---------------------------------------------------------------------------


class BumpVersion(BaseModel):
    from_: str  # alias is handled in validate so the raw key is "from"
    to: str

    @classmethod
    def from_dict(cls, d: dict) -> "BumpVersion":
        from_ = d.get("from")
        to = d.get("to")
        if from_ is None or to is None:
            raise ValueError("bump_version must have 'from' and 'to' keys")
        if from_ == to:
            raise ValueError(
                f"bump_version.from == bump_version.to ('{from_}'); version must change"
            )
        return cls(from_=from_, to=to)


# ---------------------------------------------------------------------------
# Per-fix-type patch validators
# ---------------------------------------------------------------------------


def _validate_gt_correction(patch: dict) -> None:
    if "doc_id" not in patch:
        raise ValueError("gt_correction patch must include 'doc_id'")
    changes = patch.get("changes")
    if not changes:
        raise ValueError(
            "gt_correction patch must have at least one change in 'changes'"
        )
    for i, change in enumerate(changes):
        if "field" not in change:
            raise ValueError(f"gt_correction change[{i}] missing 'field'")
        before = GtState.model_validate(change["before"])
        after = GtState.model_validate(change["after"])
        # before == after is a no-op
        if before.state == after.state and before.value == after.value:
            raise ValueError(
                f"gt_correction change[{i}]: before == after (no-op); "
                "a change must actually change the GT state or value"
            )


def _validate_scorer_config(patch: dict) -> None:
    if "field" not in patch:
        raise ValueError("scorer_config patch must include 'field'")
    if "after" not in patch:
        raise ValueError("scorer_config patch must include 'after'")
    if "bump_version" not in patch:
        raise ValueError("scorer_config patch must include 'bump_version'")
    BumpVersion.from_dict(patch["bump_version"])
    after = patch["after"]
    if not isinstance(after, list):
        raise ValueError("scorer_config patch 'after' must be a list of scorer dicts")
    for sc in after:
        ScorerRefDict.model_validate(sc)


def _validate_field_description(patch: dict) -> None:
    if "field" not in patch:
        raise ValueError("field_description patch must include 'field'")
    if "after" not in patch:
        raise ValueError("field_description patch must include 'after'")
    if "bump_version" not in patch:
        raise ValueError("field_description patch must include 'bump_version'")
    BumpVersion.from_dict(patch["bump_version"])


def _validate_task_instructions(patch: dict) -> None:
    if "after" not in patch:
        raise ValueError("task_instructions patch must include 'after'")
    if "bump_version" not in patch:
        raise ValueError("task_instructions patch must include 'bump_version'")
    BumpVersion.from_dict(patch["bump_version"])


def _validate_pipeline_prompt(patch: dict) -> None:
    if "pipeline_id" not in patch:
        raise ValueError("pipeline_prompt patch must include 'pipeline_id'")
    config_patch = patch.get("config_patch")
    if not config_patch:
        raise ValueError(
            "pipeline_prompt patch 'config_patch' must be a non-empty dict"
        )


_VALIDATORS = {
    "gt_correction": _validate_gt_correction,
    "scorer_config": _validate_scorer_config,
    "field_description": _validate_field_description,
    "task_instructions": _validate_task_instructions,
    "pipeline_prompt": _validate_pipeline_prompt,
}

_KNOWN_FIX_TYPES = set(_VALIDATORS)

# ---------------------------------------------------------------------------
# Status transition table
# ---------------------------------------------------------------------------

# {current_status: set_of_allowed_next_statuses}
_TRANSITIONS: dict[str, set[str]] = {
    "proposed": {"approved", "rejected", "applied", "failed"},
    "approved": {"applied", "rejected", "failed", "undone"},  # undone: cancel/crash recovery
    "applied": {"undone"},
    "failed": set(),  # terminal (re-apply requires a new proposal)
    "rejected": set(),  # terminal
    "undone": set(),  # terminal
}


# ---------------------------------------------------------------------------
# Proposal model
# ---------------------------------------------------------------------------


class Proposal(BaseModel):
    proposal_id: str
    run_id: str
    triage_id: Optional[str] = None
    triage_kind: Optional[str] = None
    fix_type: str
    target: dict
    patch: dict
    evidence: list[dict] = []
    rationale: Optional[str] = None
    status: str = "proposed"
    created_by: str
    created_at: str
    updated_at: Optional[str] = None
    before_blob: Optional[str] = None
    after_blob: Optional[str] = None
    result: Optional[dict] = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_proposal(
    store: Any,
    *,
    run_id: str,
    fix_type: str,
    target: dict,
    patch: dict,
    rationale: Optional[str],
    created_by: str,
    triage_id: Optional[str] = None,
    triage_kind: Optional[str] = None,
    evidence: Optional[list[dict]] = None,
) -> Proposal:
    """Validate and persist a new proposal, returning the saved Proposal.

    Raises ValueError for unknown fix_type or malformed patch.
    """
    if fix_type not in _KNOWN_FIX_TYPES:
        raise ValueError(
            f"Unknown fix_type '{fix_type}'. Must be one of: {sorted(_KNOWN_FIX_TYPES)}"
        )
    _VALIDATORS[fix_type](patch)

    p = Proposal(
        proposal_id=uuid.uuid4().hex[:12],
        run_id=run_id,
        triage_id=triage_id,
        triage_kind=triage_kind,
        fix_type=fix_type,
        target=target,
        patch=patch,
        evidence=evidence or [],
        rationale=rationale,
        status="proposed",
        created_by=created_by,
        created_at=_now(),
    )
    store.save_proposal(p)
    return p


def list_proposals(
    store: Any,
    run_id: Optional[str] = None,
    status: Optional[str] = None,
) -> list[Proposal]:
    """List proposals, optionally filtered by run_id and/or status."""
    return store.load_proposals(run_id=run_id, status=status)


def get_proposal(store: Any, proposal_id: str) -> Proposal:
    """Retrieve a single proposal by id. Raises KeyError if not found."""
    return store.load_proposal(proposal_id)


def set_status(
    store: Any,
    proposal_id: str,
    status: str,
    *,
    result: Optional[dict] = None,
    before_blob: Optional[str] = None,
    after_blob: Optional[str] = None,
) -> None:
    """Transition a proposal to a new status, enforcing the state machine.

    Raises ValueError for illegal transitions.
    """
    p = store.load_proposal(proposal_id)
    allowed = _TRANSITIONS.get(p.status, set())
    if status not in allowed:
        if not allowed:
            raise ValueError(
                f"Cannot transition from terminal status '{p.status}' "
                f"(proposal {proposal_id})"
            )
        raise ValueError(
            f"Illegal status transition '{p.status}' → '{status}' "
            f"for proposal {proposal_id}. Allowed: {sorted(allowed)}"
        )
    updates: dict[str, Any] = {"status": status, "updated_at": _now()}
    if result is not None:
        import json

        updates["result_json"] = json.dumps(result)
    if before_blob is not None:
        updates["before_blob"] = before_blob
    if after_blob is not None:
        updates["after_blob"] = after_blob
    store.update_proposal(proposal_id, **updates)
