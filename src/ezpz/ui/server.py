"""Local viewer server — Python stdlib only (no web framework, no extra deps).

`ezpz view` launches this: it serves the static SPA (ui/static/index.html), a small JSON API, and
the raw source files behind the drill-down. All *read* logic lives in the framework-free
`ezpz.ui.data`; launching a run lives in `ezpz.ui.launch`.

`api_route` is a pure function (store, path, query) -> (status, payload) so the read API is
unit-testable without binding a socket. Reads touch SQLite only. The single write path is
POST /api/run (re-run an experiment, budget-gated) — see `launch`.
"""
from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from ezpz.store.sqlite import SqliteStore
from ezpz.ui import data as D
from ezpz.ui import launch as L

STATIC_DIR = Path(__file__).resolve().parent / "static"

_IMAGE_MIME = ("image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp")


def _default_run(store: SqliteStore, requested: Optional[str]) -> Optional[str]:
    runs = [r.run_id for r in store.list_runs()]
    if requested and requested in runs:
        return requested
    return runs[-1] if runs else None  # newest (list_runs is oldest-first)


def _default_base(store: SqliteStore, run_id: str, requested: Optional[str]) -> str:
    runs = store.list_runs()
    ids = [r.run_id for r in runs]
    if requested and requested in ids:
        return requested
    cur = next((r for r in runs if r.run_id == run_id), None)
    # prefer the newest OTHER run on the same dataset × task (a diff across cohorts is meaningless)
    same = [
        r.run_id for r in reversed(runs)
        if r.run_id != run_id and cur is not None
        and r.dataset_ref == cur.dataset_ref and r.task_ref == cur.task_ref
    ]
    if same:
        return same[0]
    others = [r for r in reversed(ids) if r != run_id]
    return others[0] if others else run_id


def api_route(store: SqliteStore, path: str, query: dict[str, str]) -> tuple[int, dict]:
    """Resolve one GET API request to (http_status, json_payload). Pure + socket-free for testing."""
    run_id = _default_run(store, query.get("run"))
    if path == "/api/state":
        return 200, {"runs": D.run_menu(store), "current": run_id}

    if path == "/api/run_status":
        return 200, L.job_status(query.get("run", ""))

    if run_id is None:
        return 404, {"error": "no runs found — run `ezpz run <experiment>` first"}

    if path == "/api/leaderboard":
        slice_tag = query.get("slice", "all")
        return 200, {"run": run_id, **D.leaderboard_board(store, run_id, slice_tag)}

    if path == "/api/documents":
        return 200, {"run": run_id, "docs": D.documents_in_run(store, run_id)}

    if path == "/api/doc":
        docs = D.documents_in_run(store, run_id)
        if not docs:
            return 404, {"error": "no documents in run"}
        doc_id = query.get("doc") or ""
        if doc_id not in {d["doc_id"] for d in docs}:
            doc_id = str(docs[0]["doc_id"])
        return 200, {"run": run_id, **D.drilldown(store, run_id, doc_id)}

    if path == "/api/diff":
        base = _default_base(store, run_id, query.get("base"))
        return 200, D.diff_view(store, run_id, base)

    if path == "/api/failures":
        return 200, {"run": run_id, **D.failure_rows(store, run_id)}

    if path == "/api/analyze":
        return 200, {"run": run_id, **D.analyze(store, run_id)}

    if path == "/api/fields":
        return 200, {"run": run_id, **D.field_breakdown(store, run_id)}

    if path == "/api/cost":
        return 200, {"run": run_id, **D.cost_accuracy(store, run_id)}

    if path == "/api/estimate":
        try:
            sample = int(query.get("sample", "10"))
            cap = float(query.get("cap", "25"))
        except ValueError:
            return 400, {"error": "sample/cap must be numeric"}
        return 200, {"run": run_id, **D.estimate(store, run_id, sample, cap)}

    if path == "/api/thresholds":
        try:
            target = float(query.get("target", "0.99"))
        except ValueError:
            return 400, {"error": "target must be numeric"}
        return 200, {"run": run_id, **D.thresholds(store, run_id, target)}

    # ---- climb GET endpoints ----

    if path == "/api/climb/triage":
        from ezpz.climb.triage import triage_queue

        try:
            limit = int(query.get("limit", "50"))
        except ValueError:
            limit = 50
        return 200, {"run": run_id, "items": triage_queue(store, run_id, limit)}

    if path == "/api/climb/proposals":
        from ezpz.climb.ledger import list_proposals

        status_filter = query.get("status") or None
        proposals = list_proposals(store, run_id=run_id, status=status_filter)
        return 200, {"proposals": [p.model_dump() for p in proposals]}

    if path == "/api/climb/history":
        from ezpz.climb.history import climb_history

        return 200, climb_history(store, run_id)

    return 404, {"error": f"unknown endpoint {path}"}


def _source_bytes(store: SqliteStore, run_id: str, doc_id: str) -> tuple[bytes, str] | None:
    """Raw bytes + content-type for a document's source file, or None. Serves only the exact
    source_path the store recorded for a doc in this run (no arbitrary path access)."""
    if doc_id not in {r.doc_id for r in store.load_results(run_id)}:
        return None
    doc = store.load_documents([doc_id]).get(doc_id)
    if not doc or not doc.source_path:
        return None
    path = Path(doc.source_path)
    if not path.is_file():
        return None
    mime = doc.mime or "application/octet-stream"
    return path.read_bytes(), mime


def _make_handler(db_path: str, root: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet; the CLI prints the URL itself
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload, default=str).encode(), "application/json")

        def _store(self) -> SqliteStore:
            store = SqliteStore(db_path)
            store.init_db()
            return store

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            if path == "/api/source":
                got = _source_bytes(self._store(), query.get("run", ""), query.get("doc", ""))
                if got is None:
                    self._send(404, b"not found", "text/plain")
                else:
                    self._send(200, got[0], got[1])
                return
            if path == "/api/export":
                store = self._store()
                run_id = _default_run(store, query.get("run"))
                if run_id is None:
                    self._json(404, {"error": "no runs"})
                    return
                body = json.dumps(store.export(run_id), indent=2, default=str).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Disposition", f'attachment; filename="ezpz-{run_id}.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/api/"):
                status, payload = api_route(self._store(), path, query)
                self._json(status, payload)
                return
            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", 0) or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"error": "invalid JSON body"})
                return
            if parsed.path == "/api/run":
                run = body.get("run")
                try:
                    sample = int(body.get("sample", 0))
                    cap = float(body.get("cap", 0))
                except (TypeError, ValueError):
                    self._json(400, {"error": "sample/cap must be numeric"})
                    return
                if not run:
                    self._json(400, {"error": "missing 'run'"})
                    return
                job = L.launch(db_path, root, run, sample, cap)
                self._json(200 if job.get("status") in ("running",) else 409, job)
                return
            if parsed.path == "/api/run/cancel":
                if not body.get("run"):
                    self._json(400, {"error": "missing 'run'"})
                    return
                self._json(200, L.cancel(body["run"]))
                return

            # ---- climb POST endpoints ----

            if parsed.path == "/api/chat":
                message = body.get("message", "")
                if not message or not str(message).strip():
                    self._json(400, {"error": "missing or empty 'message'"})
                    return
                store = self._store()
                run_id = _default_run(store, body.get("run"))
                if run_id is None:
                    self._json(404, {"error": "no runs found"})
                    return
                session_id = body.get("session") or None
                try:
                    from ezpz.climb.agent import ClimbAgent, MissingKeyError
                    agent = ClimbAgent(store, root, db_path)
                    result = agent.chat(run_id, session_id, str(message))
                    self._json(200, result)
                except MissingKeyError as exc:
                    self._json(503, {"error": str(exc)})
                except Exception as exc:
                    self._json(502, {"error": "chat backend error: " + str(exc)})
                return

            if parsed.path == "/api/climb/propose":
                store = self._store()
                run_id = _default_run(store, body.get("run"))
                if run_id is None:
                    self._json(404, {"error": "no runs found"})
                    return
                fix_type = body.get("fix_type")
                target = body.get("target", {})
                patch = body.get("patch", {})
                rationale = body.get("rationale")
                if not fix_type:
                    self._json(400, {"error": "missing 'fix_type'"})
                    return
                try:
                    from ezpz.climb.ledger import create_proposal
                    p = create_proposal(
                        store,
                        run_id=run_id,
                        fix_type=fix_type,
                        target=target,
                        patch=patch,
                        rationale=rationale,
                        created_by="user",
                    )
                    self._json(200, {"proposal_id": p.proposal_id})
                except ValueError as exc:
                    self._json(400, {"error": str(exc)})
                return

            if parsed.path == "/api/climb/approve":
                proposal_id = body.get("id")
                if not proposal_id:
                    self._json(400, {"error": "missing 'id'"})
                    return
                cap = body.get("cap")
                if cap is not None:
                    try:
                        cap = float(cap)
                    except (TypeError, ValueError):
                        self._json(400, {"error": "cap must be numeric"})
                        return
                store = self._store()
                from ezpz.climb.fixes import apply_proposal
                from ezpz.climb.ledger import get_proposal, set_status
                from ezpz.store.blobs import BlobStore

                blobs = BlobStore(str(Path(db_path).parent / "blobs"))

                # Transition: proposed → approved (skip if already approved)
                try:
                    p = get_proposal(store, proposal_id)
                except KeyError:
                    self._json(404, {"error": f"proposal '{proposal_id}' not found"})
                    return
                if p.status == "proposed":
                    try:
                        set_status(store, proposal_id, "approved")
                    except ValueError as exc:
                        self._json(409, {"error": str(exc)})
                        return
                elif p.status != "approved":
                    self._json(409, {"error": f"Cannot approve from status '{p.status}'"})
                    return

                result = apply_proposal(store, blobs, root, db_path, proposal_id, cap=cap)
                status = result.get("status")

                if status == "applied":
                    self._json(200, result)
                elif status in ("running", "launched"):
                    self._json(200, result)
                elif status == "refused":
                    self._json(200, result)
                elif status == "needs_cap":
                    self._json(400, result)
                elif status in ("busy", "invalid_state"):
                    self._json(409, result)
                elif status == "failed":
                    self._json(200, result)
                else:
                    self._json(200, result)
                return

            if parsed.path == "/api/climb/reject":
                proposal_id = body.get("id")
                if not proposal_id:
                    self._json(400, {"error": "missing 'id'"})
                    return
                reason = body.get("reason")
                store = self._store()
                from ezpz.climb.ledger import get_proposal, set_status

                try:
                    get_proposal(store, proposal_id)
                except KeyError:
                    self._json(404, {"error": f"proposal '{proposal_id}' not found"})
                    return
                try:
                    reject_result: dict = {}
                    if reason:
                        reject_result["reason"] = reason
                    set_status(store, proposal_id, "rejected", result=reject_result or None)
                    self._json(200, {"status": "rejected", "proposal_id": proposal_id})
                except ValueError as exc:
                    self._json(409, {"error": str(exc)})
                return

            if parsed.path == "/api/climb/undo":
                proposal_id = body.get("id")
                if not proposal_id:
                    self._json(400, {"error": "missing 'id'"})
                    return
                store = self._store()
                from ezpz.climb.fixes import undo_proposal
                from ezpz.store.blobs import BlobStore

                blobs = BlobStore(str(Path(db_path).parent / "blobs"))
                result = undo_proposal(store, blobs, root, db_path, proposal_id)
                status = result.get("status")
                if status == "undone":
                    self._json(200, result)
                else:
                    self._json(409, result)
                return

            self._json(404, {"error": f"unknown endpoint {parsed.path}"})

        def _serve_static(self, path: str) -> None:
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR)) or not target.is_file():
                self._send(404, b"not found", "text/plain")
                return
            ctype = {
                ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
                ".svg": "image/svg+xml", ".ico": "image/x-icon",
            }.get(target.suffix, "application/octet-stream")
            self._send(200, target.read_bytes(), ctype + "; charset=utf-8")

    return Handler


def serve(
    db_path: str, host: str = "127.0.0.1", port: int = 8501,
    open_browser: bool = True, root: Optional[str] = None,
) -> None:
    """Blocking: start the viewer server and (optionally) open a browser at it.

    `root` is the eval project directory (datasets/ + tasks/) used to launch re-runs; defaults to
    the current working directory."""
    project_root = root or str(Path.cwd())
    httpd = ThreadingHTTPServer((host, port), _make_handler(db_path, project_root))
    url = f"http://{host}:{port}/"
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    print(f"ezpz viewer → {url}  (reads {db_path} · runs resolve from {project_root} · Ctrl-C)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        httpd.server_close()
