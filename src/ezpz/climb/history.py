"""Run-lineage history view-model (M8c).

Pure read-only; recomputed per call; no caching, no derived-state writes.
"""
from __future__ import annotations

from typing import Optional

from ezpz.engine.aggregate import pipeline_summary
from ezpz.store.sqlite import SqliteStore


def climb_history(store: SqliteStore, run_id: str) -> dict:
    """Return the climb history chain anchored at *run_id*.

    Parameters
    ----------
    store
        Open SqliteStore for the project DB.
    run_id
        The run to anchor the history at (typically the most recent run).

    Returns
    -------
    dict with keys:

    - ``"chain"``: list of entry dicts, oldest → newest.
    - ``"scalar"``: ``"best_micro_accuracy"`` — the optimization objective.

    Each entry has:

    - ``run_id``, ``started_at``, ``launched_from``, ``proposal_id``, ``task_ref``
    - ``summary``: ``{pipeline_id: {accuracy, accuracy_macro, …}}`` (pipeline_summary output)
    - ``applied``: list of applied/undone proposals whose ``run_id`` is this run
    - ``best_accuracy``: max micro accuracy across pipelines (``None`` if no scores)
    - ``open_triage``: item count for the LAST run in the chain; ``None`` for older entries
    """
    # ---- Step 1: walk backward via env.launched_from (cycle-guarded) ----
    backward_chain: list[str] = []
    seen: set[str] = set()
    current = run_id
    while current and current not in seen:
        seen.add(current)
        try:
            run = store.load_run(current)
        except KeyError:
            break
        backward_chain.append(current)
        parent = run.env.get("launched_from")
        if not parent:
            break
        current = parent

    # Reverse so the list is oldest → newest
    backward_chain.reverse()
    chain_ids: list[str] = list(backward_chain)
    chain_set: set[str] = set(chain_ids)

    # ---- Step 2: forward-collect children (cycle-guarded) ----
    # Any run whose env.launched_from is in the chain, not already in the chain.
    all_runs = store.list_runs()
    children = [
        r for r in all_runs
        if r.run_id not in chain_set and r.env.get("launched_from") in chain_set
    ]
    children.sort(key=lambda r: r.started_at or "")
    for r in children:
        if r.run_id not in seen:  # cycle guard
            seen.add(r.run_id)
            chain_ids.append(r.run_id)
            chain_set.add(r.run_id)

    # ---- Step 3: load proposals for all runs in the chain ----
    all_proposals: list = []
    for rid in chain_ids:
        try:
            props = store.load_proposals(run_id=rid)
            all_proposals.extend(props)
        except Exception:
            pass

    # ---- Step 4: build entries ----
    entries: list[dict] = []
    last_idx = len(chain_ids) - 1

    for i, rid in enumerate(chain_ids):
        try:
            run = store.load_run(rid)
        except KeyError:
            continue

        scores = store.load_scores(rid)
        results = store.load_results(rid)
        summary = pipeline_summary(scores, results) if (scores or results) else {}

        best_accuracy: Optional[float] = None
        if summary:
            accs = [
                v["accuracy"]
                for v in summary.values()
                if isinstance(v.get("accuracy"), (int, float))
            ]
            if accs:
                best_accuracy = max(accs)

        # Applied/undone proposals FOR this run (free fixes rescore the source run)
        applied = [
            {
                "proposal_id": p.proposal_id,
                "fix_type": p.fix_type,
                "delta_summary": (p.result or {}).get("delta"),
            }
            for p in all_proposals
            if p.run_id == rid and p.status in ("applied", "undone")
        ]

        # open_triage only for the last run in the chain (most actionable)
        open_triage: Optional[int] = None
        if i == last_idx:
            try:
                from ezpz.climb.triage import triage_queue
                open_triage = len(triage_queue(store, rid))
            except Exception:
                open_triage = 0

        entries.append({
            "run_id": rid,
            "started_at": run.started_at,
            "launched_from": run.env.get("launched_from"),
            "proposal_id": run.env.get("proposal_id"),
            "task_ref": run.task_ref,
            "summary": summary,
            "applied": applied,
            "best_accuracy": best_accuracy,
            "open_triage": open_triage,
        })

    return {"chain": entries, "scalar": "best_micro_accuracy"}
