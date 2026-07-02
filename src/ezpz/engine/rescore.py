"""Re-score a cached run without any network calls.

Factored out of ``cli/main.py:score`` with two important semantic fixes:

1. Cache keys use the PINNED task's schema_hash (``store.load_task(run.task_ref)``), not
   the override's hash.  The raws were cached under the pinned hash; using an edited
   task's hash would silently miss every cell.

2. Merge-preserve: every existing FieldScore for cells whose cache entry is absent is
   KEPT verbatim.  The old CLI code silently dropped scores for cache-missing cells —
   that is a bug this module fixes.  One ``store.replace_scores`` call at the end
   atomically swaps in the merged list.
"""

from __future__ import annotations

from typing import Optional

from ezpz.adapters.registry import get_adapter
from ezpz.core.document import GroundTruth
from ezpz.core.score import FieldScore
from ezpz.core.task import Task
from ezpz.engine.aggregate import paired_compare, pipeline_summary
from ezpz.engine.cache import RawResponseCache, cache_key
from ezpz.engine.executor import normalize_mapped, score_fields
from ezpz.store.sqlite import SqliteStore


def rescore_run(
    store: SqliteStore,
    cache: RawResponseCache,
    run_id: str,
    task_override: Optional[Task] = None,
    only_doc_ids: Optional[set[str]] = None,
) -> dict:
    """Re-score a run's cached extractions; return before/after/per-pipeline delta.

    Parameters
    ----------
    store:
        The SQLite store holding the run's results, scores, and ground truth.
    cache:
        The raw-response cache.  Cache keys are ALWAYS derived from the pinned task's
        schema_hash; ``task_override`` only controls how the raw is interpreted and
        scored, not where it is found.
    run_id:
        The run to re-score.
    task_override:
        If given, use this task for ``pipeline.map`` / ``normalize_mapped`` /
        ``score_fields``; the scoring schema may differ from the stored one.
        Cache lookup still uses the PINNED schema hash (invariant).
    only_doc_ids:
        If given, only re-score cells for these document ids.  All other existing
        FieldScores are kept verbatim (merge-preserve).

    Returns
    -------
    dict with keys:
        before       — ``pipeline_summary`` dict before rescoring
        after        — ``pipeline_summary`` dict after rescoring
        per_pipeline — ``{pipeline_id: paired_compare(...)}`` for each pipeline
        n_rescored   — number of cells (doc × pipeline) that were actually rescored
    """
    run = store.load_run(run_id)

    # Cache keys ALWAYS come from the pinned task.
    pinned = store.load_task(run.task_ref)
    pinned_schema_hash = pinned.schema_hash()

    # Scoring task: override if given, else the pinned task.
    scoring_task = task_override if task_override is not None else pinned

    pipelines = {pc.config_hash: get_adapter(pc.adapter)(pc) for pc in run.pipelines}
    results = store.load_results(run_id)
    existing_scores = store.load_scores(run_id)

    # Before-metrics (snapshot before any change)
    before_summary = pipeline_summary(existing_scores, results)

    # Determine which cells to re-score: those with a cache hit that match only_doc_ids
    cells_to_rescore: set[tuple[str, str]] = set()
    for r in results:
        if only_doc_ids is not None and r.doc_id not in only_doc_ids:
            continue
        key = cache_key(r.doc_id, r.pipeline_id, pinned_schema_hash)
        if cache.get(key) is not None:
            cells_to_rescore.add((r.doc_id, r.pipeline_id))

    # Re-score each eligible cell
    new_scores_by_cell: dict[tuple[str, str], list[FieldScore]] = {}
    for r in results:
        cell = (r.doc_id, r.pipeline_id)
        if cell not in cells_to_rescore:
            continue
        pipeline = pipelines.get(r.pipeline_id)
        if pipeline is None:
            continue
        key = cache_key(r.doc_id, r.pipeline_id, pinned_schema_hash)
        cached = cache.get(key)
        if cached is None:
            continue  # cache entry was evicted between the check and now
        gt_fields = store.load_ground_truth(run_id, r.doc_id)
        gt = (
            GroundTruth(doc_id=r.doc_id, fields=gt_fields)
            if gt_fields is not None
            else None
        )
        norm = normalize_mapped(pipeline.map(cached["raw"], scoring_task), scoring_task)
        new_scores_by_cell[cell] = score_fields(
            norm, gt, scoring_task, run.scorers, r.doc_id, r.pipeline_id
        )

    n_rescored = len(new_scores_by_cell)

    # Merge-preserve: keep existing scores for cells that were not rescored.
    rescored_cells = set(new_scores_by_cell.keys())
    kept = [
        s for s in existing_scores if (s.doc_id, s.pipeline_id) not in rescored_cells
    ]
    new_flat = [s for cell_scores in new_scores_by_cell.values() for s in cell_scores]
    merged = kept + new_flat

    # ONE atomic replace — a crash here can't leave a run with zero scores
    store.replace_scores(run_id, merged)

    # After-metrics
    after_summary = pipeline_summary(merged, results)

    # Per-pipeline paired compare: new vs old scores for each pipeline
    per_pipeline: dict[str, dict] = {}
    for pc in run.pipelines:
        pid = pc.config_hash
        per_pipeline[pid] = paired_compare(
            [s for s in new_flat if s.pipeline_id == pid],
            [s for s in existing_scores if s.pipeline_id == pid],
        )

    return {
        "before": before_summary,
        "after": after_summary,
        "per_pipeline": per_pipeline,
        "n_rescored": n_rescored,
    }
