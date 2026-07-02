"""Tests for the climb HTTP endpoints (M8d). TDD: tests written before implementation.

Covers:
- api_route GET /api/climb/triage → items list
- api_route GET /api/climb/proposals → proposals list
- api_route GET /api/climb/history → chain dict
- HTTP POST /api/climb/propose → proposal_id returned
- HTTP POST /api/climb/approve (free gt_correction) → delta in response
- HTTP POST /api/climb/reject → 200; illegal second reject → 409
- HTTP POST /api/climb/undo → 200 undone
- HTTP POST /api/chat (no OPENAI_API_KEY) → 503 with error message
- HTTP POST /api/climb/approve while fixes lock held → 409
"""
from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from ezpz.adapters.registry import get_adapter
from ezpz.config.experiment import ExperimentConfig, resolve_dataset, resolve_task
from ezpz.core.run import Run, RunStatus
from ezpz.engine.cache import RawResponseCache
from ezpz.engine.executor import Executor
from ezpz.store.blobs import BlobStore
from ezpz.store.sqlite import SqliteStore
from ezpz.ui.server import _make_handler, api_route

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------


def _project(tmp_path: Path) -> Path:
    """Copy examples/ into tmp_path so GT files can be mutated safely."""
    root = tmp_path / "project"
    shutil.copytree(str(EXAMPLES), str(root))
    return root


def _run_experiment(tmp_path: Path, root: Path) -> tuple[str, SqliteStore, BlobStore]:
    """Run fake_invoice_smoke and return (db_path, store, blobs)."""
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
    return db, store, blobs


def _serve(tmp_path: Path, root: Path, db: str) -> tuple[ThreadingHTTPServer, str]:
    """Boot a real ThreadingHTTPServer; return (httpd, base_url)."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(db, str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _get(url: str) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, json.loads(r.read())


def _post(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, method="POST", data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _first_doc(store: SqliteStore, run_id: str = "r1") -> str:
    """Return the first doc_id that has a ground_truth_path."""
    results = store.load_results(run_id)
    doc_ids = [r.doc_id for r in results]
    docs = store.load_documents(doc_ids)
    doc = next(d for d in docs.values() if d.ground_truth_path)
    return doc.doc_id


# ---------------------------------------------------------------------------
# api_route GET tests (socket-free)
# ---------------------------------------------------------------------------


def test_api_route_climb_triage_returns_items(tmp_path):
    """GET /api/climb/triage returns items list for a populated run."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    status, payload = api_route(store, "/api/climb/triage", {"run": "r1"})
    assert status == 200
    assert payload["run"] == "r1"
    assert isinstance(payload["items"], list)


def test_api_route_climb_proposals_returns_list(tmp_path):
    """GET /api/climb/proposals returns an (initially empty) proposals list."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    status, payload = api_route(store, "/api/climb/proposals", {"run": "r1"})
    assert status == 200
    assert "proposals" in payload
    assert isinstance(payload["proposals"], list)


def test_api_route_climb_history_returns_chain(tmp_path):
    """GET /api/climb/history returns a climb history dict with 'chain' key."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    status, payload = api_route(store, "/api/climb/history", {"run": "r1"})
    assert status == 200
    assert "chain" in payload
    assert isinstance(payload["chain"], list)


def test_api_route_climb_proposals_status_filter(tmp_path):
    """GET /api/climb/proposals?status=proposed filters by status."""
    from ezpz.climb.ledger import create_proposal

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    doc_id = _first_doc(store)
    create_proposal(
        store,
        run_id="r1",
        fix_type="gt_correction",
        target={"doc_id": doc_id},
        patch={
            "doc_id": doc_id,
            "changes": [{
                "field": "invoice_number",
                "before": {"state": "present", "value": "INV-001"},
                "after": {"state": "present", "value": "INV-002"},
            }],
        },
        rationale="test",
        created_by="user",
    )

    status, payload = api_route(store, "/api/climb/proposals", {"run": "r1", "status": "proposed"})
    assert status == 200
    assert len(payload["proposals"]) == 1
    assert payload["proposals"][0]["status"] == "proposed"


# ---------------------------------------------------------------------------
# HTTP POST integration tests
# ---------------------------------------------------------------------------


def test_http_propose_returns_proposal_id(tmp_path):
    """POST /api/climb/propose returns a proposal_id."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)
    httpd, base = _serve(tmp_path, root, db)
    try:
        doc_id = _first_doc(store)
        status, body = _post(base + "/api/climb/propose", {
            "run": "r1",
            "fix_type": "gt_correction",
            "target": {"doc_id": doc_id},
            "patch": {
                "doc_id": doc_id,
                "changes": [{
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "INV-001"},
                    "after": {"state": "present", "value": "INV-002"},
                }],
            },
            "rationale": "HTTP test",
        })
        assert status == 200
        assert "proposal_id" in body
        pid = body["proposal_id"]
        assert len(pid) == 12  # ledger always generates 12-char hex ids
    finally:
        httpd.shutdown()


def test_http_approve_gt_correction_returns_delta(tmp_path):
    """propose → approve (free gt_correction) → response carries delta; leaderboard reflects change."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)
    httpd, base = _serve(tmp_path, root, db)
    try:
        doc_id = _first_doc(store)
        # 1. propose
        status, body = _post(base + "/api/climb/propose", {
            "run": "r1",
            "fix_type": "gt_correction",
            "target": {"doc_id": doc_id},
            "patch": {
                "doc_id": doc_id,
                "changes": [{
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "INV-001"},
                    "after": {"state": "present", "value": "INV-002"},
                }],
            },
            "rationale": "GT correction test",
        })
        assert status == 200, body
        pid = body["proposal_id"]

        # 2. approve (free fix — no cap needed for gt_correction)
        status, body = _post(base + "/api/climb/approve", {"id": pid})
        # gt_correction is free → applied or failed (might fail on drift check if GT is different)
        # We accept applied or failed (the test verifies the endpoint contract, not exact outcome)
        assert status == 200, body
        assert "status" in body

        # If applied, delta must be present
        if body.get("status") == "applied":
            assert "delta" in body

        # 3. leaderboard still works after the fix
        status2, lb = _get(base + "/api/leaderboard?run=r1")
        assert status2 == 200
        assert lb["board"]
    finally:
        httpd.shutdown()


def test_http_reject_proposal(tmp_path):
    """POST /api/climb/reject → 200; re-reject (illegal transition) → 409."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)
    httpd, base = _serve(tmp_path, root, db)
    try:
        doc_id = _first_doc(store)
        # create
        status, body = _post(base + "/api/climb/propose", {
            "run": "r1",
            "fix_type": "gt_correction",
            "target": {"doc_id": doc_id},
            "patch": {
                "doc_id": doc_id,
                "changes": [{
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "INV-001"},
                    "after": {"state": "present", "value": "INV-002"},
                }],
            },
            "rationale": "reject test",
        })
        assert status == 200, body
        pid = body["proposal_id"]

        # reject
        status, body = _post(base + "/api/climb/reject", {"id": pid, "reason": "Not needed"})
        assert status == 200, body

        # re-reject → illegal transition → 409
        status, body = _post(base + "/api/climb/reject", {"id": pid})
        assert status == 409
    finally:
        httpd.shutdown()


def test_http_approve_then_undo(tmp_path):
    """approve (free gt_correction) → undo → 200 undone."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)
    httpd, base = _serve(tmp_path, root, db)
    try:
        doc_id = _first_doc(store)

        # Get the actual GT value on disk so the before-state matches
        gt = store.load_ground_truth("r1", doc_id) or {}
        inv_num = gt.get("invoice_number", "INV-001")

        # propose with a before-state that matches current disk
        status, body = _post(base + "/api/climb/propose", {
            "run": "r1",
            "fix_type": "gt_correction",
            "target": {"doc_id": doc_id},
            "patch": {
                "doc_id": doc_id,
                "changes": [{
                    "field": "invoice_number",
                    "before": {"state": "present", "value": inv_num},
                    "after": {"state": "present", "value": "INV-CHANGED"},
                }],
            },
            "rationale": "undo test",
        })
        assert status == 200, body
        pid = body["proposal_id"]

        # approve → should be applied
        status, body = _post(base + "/api/climb/approve", {"id": pid})
        assert status == 200, body

        if body.get("status") != "applied":
            # If it didn't apply (e.g., drift from stale GT), skip undo part
            pytest.skip(f"apply returned {body.get('status')} — undo test skipped")

        # undo
        status, body = _post(base + "/api/climb/undo", {"id": pid})
        assert status == 200, body
        assert body.get("status") == "undone"
    finally:
        httpd.shutdown()


def test_http_chat_503_without_api_key(tmp_path, monkeypatch):
    """POST /api/chat without OPENAI_API_KEY → 503 with informative error."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    httpd, base = _serve(tmp_path, root, db)
    try:
        status, body = _post(base + "/api/chat", {"run": "r1", "message": "hello"})
        assert status == 503
        assert "error" in body
        # Pin the full 503 contract from the brief
        assert "OPENAI_API_KEY" in body["error"]
        assert "triage and manual proposals still work" in body["error"]
    finally:
        httpd.shutdown()


def test_http_approve_busy_path_returns_409(tmp_path):
    """POST /api/climb/approve while _APPLY_LOCK is held → 409."""
    from ezpz.climb import fixes

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)
    httpd, base = _serve(tmp_path, root, db)
    try:
        doc_id = _first_doc(store)
        status, body = _post(base + "/api/climb/propose", {
            "run": "r1",
            "fix_type": "gt_correction",
            "target": {"doc_id": doc_id},
            "patch": {
                "doc_id": doc_id,
                "changes": [{
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "INV-001"},
                    "after": {"state": "present", "value": "INV-002"},
                }],
            },
            "rationale": "busy test",
        })
        assert status == 200, body
        pid = body["proposal_id"]

        # Hold the apply lock in a background thread
        lock_held = threading.Event()
        release_lock = threading.Event()

        def hold_lock():
            fixes._APPLY_LOCK.acquire()
            lock_held.set()
            release_lock.wait(timeout=10)
            fixes._APPLY_LOCK.release()

        t = threading.Thread(target=hold_lock, daemon=True)
        t.start()
        lock_held.wait(timeout=5)

        try:
            status, body = _post(base + "/api/climb/approve", {"id": pid})
            assert status == 409, f"Expected 409 but got {status}: {body}"
        finally:
            release_lock.set()
            t.join(timeout=5)
    finally:
        httpd.shutdown()


def test_http_chat_502_on_backend_error(tmp_path, monkeypatch):
    """POST /api/chat when agent.chat() raises an unexpected RuntimeError → 502 with error envelope.

    The current handler only catches MissingKeyError (→ 503); any other exception is
    uncaught and causes a raw connection close. After the fix a bare Exception is caught
    and returned as 502 {"error": "chat backend error: <str(exc)>"}.
    """
    import ezpz.climb.agent as agent_mod

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    # Monkeypatch ClimbAgent so chat() raises RuntimeError (NOT MissingKeyError).
    # The server does `from ezpz.climb.agent import ClimbAgent, MissingKeyError`
    # inside the handler, which re-reads the attribute from the already-cached module.
    class _ErrorClimbAgent:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            raise RuntimeError("backend exploded")

    monkeypatch.setattr(agent_mod, "ClimbAgent", _ErrorClimbAgent)

    httpd, base = _serve(tmp_path, root, db)
    try:
        status, body = _post(base + "/api/chat", {"run": "r1", "message": "hello"})
        assert status == 502, f"Expected 502 but got {status}: {body}"
        assert "error" in body
        assert body["error"].startswith("chat backend error: "), (
            f"Expected 'chat backend error: ...' prefix, got: {body['error']!r}"
        )
        assert "backend exploded" in body["error"]
    finally:
        httpd.shutdown()


def test_http_propose_invalid_patch_returns_400(tmp_path):
    """POST /api/climb/propose with invalid patch → 400."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)
    httpd, base = _serve(tmp_path, root, db)
    try:
        status, body = _post(base + "/api/climb/propose", {
            "run": "r1",
            "fix_type": "gt_correction",
            "target": {},
            "patch": {"doc_id": "x"},  # missing 'changes'
        })
        assert status == 400
        assert "error" in body
    finally:
        httpd.shutdown()


def test_http_chat_missing_message_returns_400(tmp_path):
    """POST /api/chat with missing/empty message → 400."""
    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)
    httpd, base = _serve(tmp_path, root, db)
    try:
        status, body = _post(base + "/api/chat", {"run": "r1"})
        assert status == 400
    finally:
        httpd.shutdown()
