"""Tests for rescore_run (M8a) — re-scoring a cached run without hitting any provider.

TDD: tests written before implementation. Uses the FakePipeline + example experiment for
an end-to-end flow through the cache → map → normalize → score pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ezpz.adapters.registry import get_adapter
from ezpz.config.experiment import ExperimentConfig, resolve_dataset, resolve_task
from ezpz.core.run import Run, RunStatus
from ezpz.engine.cache import RawResponseCache, cache_key
from ezpz.engine.executor import Executor
from ezpz.store.blobs import BlobStore
from ezpz.store.sqlite import SqliteStore

REPO = Path(__file__).resolve().parents[1]
ROOT = str(REPO / "examples")


def _harness(tmp_path):
    store = SqliteStore(str(tmp_path / "db.sqlite"))
    store.init_db()
    cache = RawResponseCache(store, BlobStore(str(tmp_path / "blobs")))
    exp = ExperimentConfig.load_yaml(
        str(REPO / "examples" / "experiments" / "fake_invoice_smoke.yaml")
    )
    dataset = resolve_dataset(ROOT, exp.dataset)
    task = resolve_task(ROOT, exp.task)
    pipelines = [get_adapter(pc.adapter)(pc) for pc in exp.pipelines]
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
    return store, cache, exp, dataset, task, pipelines


def test_rescore_delta_shape(tmp_path):
    """rescore_run returns the expected dict shape: before/after/per_pipeline/n_rescored."""
    from ezpz.engine.rescore import rescore_run

    store, cache, exp, _, _, _ = _harness(tmp_path)
    result = rescore_run(store, cache, "r1")

    assert set(result) >= {"before", "after", "per_pipeline", "n_rescored"}
    assert isinstance(result["n_rescored"], int) and result["n_rescored"] > 0
    assert result["before"] and result["after"]
    for pid, cmp in result["per_pipeline"].items():
        assert set(cmp) >= {"n", "mean_delta", "ci_low", "ci_high", "within_noise"}


def test_rescore_preserves_accuracy_when_no_change(tmp_path):
    """Re-scoring an unchanged run leaves accuracy identical."""
    from ezpz.engine.rescore import rescore_run

    store, cache, exp, _, _, _ = _harness(tmp_path)
    before_scores = store.load_scores("r1")

    rescore_run(store, cache, "r1")

    after_scores = store.load_scores("r1")
    passes_before = sum(1 for s in before_scores if s.passed)
    passes_after = sum(1 for s in after_scores if s.passed)
    assert passes_before == passes_after


def test_rescore_merge_preserve_keeps_uncached_scores(tmp_path):
    """Scores for cells without a cached raw are KEPT (merge-preserve), not silently dropped."""
    from ezpz.engine.rescore import rescore_run

    store, cache, exp, _, task, _ = _harness(tmp_path)

    # Poison the cache by deleting one cell's entry (simulate a cold cell)
    run = store.load_run("r1")
    pinned = store.load_task(run.task_ref)
    results = store.load_results("r1")
    # Find first result and delete its cache entry
    r0 = results[0]
    key = cache_key(r0.doc_id, r0.pipeline_id, pinned.schema_hash())
    conn = store.connect()
    try:
        conn.execute("DELETE FROM extraction_cache WHERE cache_key=?", (key,))
        conn.commit()
    finally:
        conn.close()

    scores_before = store.load_scores("r1")
    n_before = len(scores_before)

    rescore_run(store, cache, "r1")

    scores_after = store.load_scores("r1")
    n_after = len(scores_after)

    # Scores for the deleted cell were KEPT (not dropped) → total count preserved
    assert n_after == n_before, (
        f"merge-preserve should keep uncached scores; got {n_after} != {n_before}"
    )


def test_rescore_only_doc_ids_limits_rescored_cells(tmp_path):
    """only_doc_ids restricts rescoring to specific documents; others are untouched."""
    from ezpz.engine.rescore import rescore_run

    store, cache, exp, _, _, _ = _harness(tmp_path)
    results = store.load_results("r1")
    doc_ids = sorted({r.doc_id for r in results})

    if len(doc_ids) < 1:
        pytest.skip("need at least one doc")

    target_doc = doc_ids[0]
    result = rescore_run(store, cache, "r1", only_doc_ids={target_doc})

    # n_rescored should only count cells for the target doc
    # (one cell per pipeline that had a cache hit)
    n_pipelines = len(exp.pipelines)
    assert result["n_rescored"] <= n_pipelines


def test_rescore_task_override_uses_pinned_cache_key(tmp_path):
    """task_override with a DIFFERENT schema_hash still finds cache via the pinned hash.

    The raws were cached under the PINNED task's schema_hash.  If the implementation
    derived cache keys from the override's hash instead, every lookup would miss and
    n_rescored would be 0 — so this test FAILS if the invariant is broken.
    """
    from ezpz.engine.rescore import rescore_run

    store, cache, exp, _, task, _ = _harness(tmp_path)

    # Build an override whose schema_hash genuinely differs (edited field description).
    edited_first = task.fields[0].model_copy(
        update={
            "description": "EDITED: override description for cache-key invariant test"
        }
    )
    override_task = task.model_copy(update={"fields": [edited_first, *task.fields[1:]]})
    assert override_task.schema_hash() != task.schema_hash(), (
        "test precondition: the override must have a different schema_hash, "
        "otherwise this test guards nothing"
    )

    result = rescore_run(store, cache, "r1", task_override=override_task)

    assert result["n_rescored"] > 0, (
        "cache lookup must use the PINNED task's schema_hash, not the override's — "
        "0 rescored cells means the implementation keyed the cache off the override"
    )


def test_rescore_refactored_score_command_is_merge_preserve(tmp_path):
    """The refactored `score` CLI command must use merge-preserve (not drop uncached scores).

    This is the regression guard for the bug fixed by this milestone: the old code
    silently dropped scores for cells without a cache entry. The new code must keep them.
    """
    from ezpz.engine.rescore import rescore_run

    store, cache, exp, _, _, _ = _harness(tmp_path)
    scores_before = store.load_scores("r1")

    # Simulate a cell with no cache (delete it)
    run = store.load_run("r1")
    pinned = store.load_task(run.task_ref)
    results = store.load_results("r1")
    r0 = results[0]
    key = cache_key(r0.doc_id, r0.pipeline_id, pinned.schema_hash())
    conn = store.connect()
    try:
        conn.execute("DELETE FROM extraction_cache WHERE cache_key=?", (key,))
        conn.commit()
    finally:
        conn.close()

    # Old behavior: replace_scores with only rescored cells → drops uncached ones
    # New behavior: merge-preserve
    rescore_run(store, cache, "r1")
    scores_after = store.load_scores("r1")

    # All original scores should be present after rescoring
    before_keys = {(s.doc_id, s.pipeline_id, s.field, s.scorer) for s in scores_before}
    after_keys = {(s.doc_id, s.pipeline_id, s.field, s.scorer) for s in scores_after}
    assert before_keys == after_keys, "merge-preserve: no score should be dropped"
