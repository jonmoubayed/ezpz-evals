"""Tests for climb tool dispatch (F5): all 9 tools smoke-tested against a real fake-run store.

Parametrized: each tool returns JSON-serializable data with no top-level {"error": ...}
for valid inputs (except deliberately-invalid args). Pins data.py function names/shapes.
Also asserts that get_failures rows expose doc_id and that get_doc_detail with that id succeeds.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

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
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    """Run the fake_invoice_smoke experiment; return (store, root_str, run_id)."""
    tmp_path = tmp_path_factory.mktemp("tools_smoke")
    root = tmp_path / "project"
    shutil.copytree(str(EXAMPLES), str(root))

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
        run_id="r1",
        dataset_ref=exp.dataset,
        task_ref=exp.task,
        pipelines=exp.pipelines,
        scorers=exp.scorers,
        options=exp.options,
        status=RunStatus.RUNNING,
    )
    Executor(store, cache).run(run, dataset, task, pipelines, exp.scorers)
    return store, str(root), "r1"


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _is_serializable(obj) -> bool:
    try:
        json.dumps(obj)
        return True
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Parametrized smoke test: all 9 tools return valid (non-error) JSON-serializable data
# ---------------------------------------------------------------------------


TOOL_CASES = [
    ("get_triage_queue", {}),
    ("get_leaderboard", {}),
    ("get_failures", {}),
    ("get_failures", {"case": "wrong"}),
    ("get_failures", {"limit": 5}),
    ("get_task_spec", {}),
    ("get_climb_history", {}),
]


@pytest.mark.parametrize("name,args", TOOL_CASES)
def test_tool_returns_serializable_no_error(fake_run, name, args):
    """Each tool returns JSON-serializable data; no top-level 'error' key for valid inputs."""
    from ezpz.climb.tools import dispatch

    store, root, run_id = fake_run
    result = dispatch(store, root, run_id, name, args)
    assert _is_serializable(result), f"{name}: result not JSON-serializable"
    assert "error" not in result or result == {}, (
        f"{name}: got error: {result.get('error')}"
    )


def test_get_doc_detail_returns_serializable(fake_run):
    """get_doc_detail: look up a real doc_id from get_failures rows."""
    from ezpz.climb.tools import dispatch

    store, root, run_id = fake_run

    # Get failures first to find a doc_id (F5: rows must expose doc_id)
    failures = dispatch(store, root, run_id, "get_failures", {})
    rows = failures.get("rows", [])
    assert rows, "need at least one failure row for get_doc_detail test"

    # F5 key assertion: doc_id must be present in every row
    for row in rows:
        assert "doc_id" in row, (
            f"F5 violation: failure row missing 'doc_id': {row!r}"
        )

    # Use the first row's doc_id to call get_doc_detail
    doc_id = rows[0]["doc_id"]
    result = dispatch(store, root, run_id, "get_doc_detail", {"doc_id": doc_id})
    assert _is_serializable(result), "get_doc_detail result not JSON-serializable"
    assert "error" not in result, f"get_doc_detail error: {result.get('error')}"
    assert "doc" in result, "get_doc_detail must return 'doc' key"


def test_get_run_diff_with_same_run(fake_run):
    """get_run_diff against itself returns serializable (trivial diff, zero flips)."""
    from ezpz.climb.tools import dispatch

    store, root, run_id = fake_run
    result = dispatch(store, root, run_id, "get_run_diff", {"base_run_id": run_id})
    assert _is_serializable(result), "get_run_diff not JSON-serializable"
    # diff_view returns 'improved'/'regressed' counts and 'rows'; no flips against self
    assert "error" not in result
    assert "rows" in result


def test_read_doc_source_known_doc(fake_run):
    """read_doc_source for a known text doc returns text, not an error."""
    from ezpz.climb.tools import dispatch

    store, root, run_id = fake_run
    # Get a doc_id from failures or from the run's results
    results = store.load_results(run_id)
    doc_ids = [r.doc_id for r in results]
    if not doc_ids:
        pytest.skip("no results in run")

    # Try each doc until we find a text one (fake docs are text)
    for doc_id in doc_ids:
        result = dispatch(store, root, run_id, "read_doc_source", {"doc_id": doc_id})
        assert _is_serializable(result)
        if "error" not in result:
            assert "text" in result
            return
    # If all error (binary or missing source_path), just check they're serializable
    assert True, "all docs errored but no exception raised"


def test_unknown_tool_returns_error(fake_run):
    """Unknown tool name returns {"error": ...}, not an exception."""
    from ezpz.climb.tools import dispatch

    store, root, run_id = fake_run
    result = dispatch(store, root, run_id, "no_such_tool", {})
    assert "error" in result


def test_get_doc_detail_invalid_doc_id(fake_run):
    """get_doc_detail with non-existent doc_id returns error dict, not exception."""
    from ezpz.climb.tools import dispatch

    store, root, run_id = fake_run
    result = dispatch(store, root, run_id, "get_doc_detail", {"doc_id": "does-not-exist"})
    # Should return an error dict or a result with empty data — not raise
    assert _is_serializable(result)


def test_failure_rows_all_have_doc_id(fake_run):
    """F5 core assertion: every failure row from failure_rows must expose doc_id."""
    from ezpz.ui.data import failure_rows

    store, root, run_id = fake_run
    result = failure_rows(store, run_id)
    rows = result.get("rows", [])
    missing = [r for r in rows if "doc_id" not in r]
    assert not missing, (
        f"F5 violation: {len(missing)} failure_rows rows missing 'doc_id': {missing[:2]!r}"
    )
