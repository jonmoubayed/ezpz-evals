# Google Drive Sync (`ezpz drive`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ezpz drive pull/push/status` — materialize a Google Drive folder into a normal local dataset, push hill-climb GT corrections back with a per-file drift check, and upload run exports; Drive is a sync remote, never a runtime dependency.

**Architecture:** One transport class (`remotes/gdrive.py:DriveClient`, lazy Google SDK, injectable service) + pure sync logic (`remotes/sync.py`: pull/push/status over any client object) + a Typer sub-app in `cli/main.py`. Per-dataset sync record `datasets/<name>/.drive.json` (folder ids + per-file drive_id/md5) powers all drift detection. Executor/adapters/store/climb: untouched.

**Tech Stack:** Python 3.12, Typer/rich (existing), `google-api-python-client` + `google-auth-oauthlib` as NEW optional extra `.[gdrive]` (lazy imports only).

**Spec:** `docs/superpowers/specs/2026-07-02-gdrive-sync-design.md` — read it first; it is the requirements source.

## Global Constraints

- New deps ONLY under the `gdrive` optional extra; every Google import is lazy (inside functions/methods) — `import ezpz.remotes.gdrive` must succeed without the extra installed.
- Secrets convention: OAuth client-secrets path from env var `EZPZ_GDRIVE_CREDENTIALS`; token cached at `~/.ezpz/gdrive_token.json` written with mode 0600; never log secret material.
- OAuth scope is exactly `https://www.googleapis.com/auth/drive` (full — we read shared folders AND update existing files).
- No network in tests, ever. Transport is tested via injected fake `service`/modules; sync logic via a dict-backed fake client.
- Expected failures (missing extra, missing creds, drift, offline) are clear CLI messages / per-file report rows, not tracebacks; partial failures exit non-zero after processing remaining files.
- Runs stay local: no change to executor, adapters, scorers, store, cache, climb.
- Pull NEVER overwrites a locally-modified file without `--force`; push NEVER overwrites a remote file whose md5 moved since pull; deletions only with `--prune` and only when the local file is unmodified.
- Manifest merge preserves existing records' `slug`/`mime`/`doc_type`/`tags`/`notes` (keyed by `path`); output deterministic (sorted by path). `doc_id` is NOT written — it's content-derived at load time.
- Type-annotate public interfaces; `pytest` + `ruff check` green after every task; commits end with `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.
- Execution starts on a FRESH branch off origin/main (independent of PR #6); first commit adds the spec + this plan (copy both from the hill-climb worktree where they are untracked).

---

### Task 1: Package scaffold, folder-ref parsing, sync-state IO, `.[gdrive]` extra

**Files:**
- Create: `src/ezpz/remotes/__init__.py`, `src/ezpz/remotes/sync.py` (state IO + helpers only in this task)
- Create: `src/ezpz/remotes/gdrive.py` (just `parse_folder_ref` in this task)
- Modify: `pyproject.toml` (optional-dependencies)
- Test: `tests/test_drive_sync.py`

**Interfaces:**
- Produces: `parse_folder_ref(ref: str) -> str`; `SYNC_FILE = ".drive.json"`; `load_sync_state(dataset_dir: Path) -> dict | None`; `save_sync_state(dataset_dir: Path, state: dict) -> None`; `local_md5(path: Path) -> str`; `slugify(stem: str) -> str`. Later tasks import all of these.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_drive_sync.py
"""Google Drive sync — pure logic tested against fakes; no network, no Google SDK."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ezpz.remotes.gdrive import parse_folder_ref
from ezpz.remotes.sync import (
    SYNC_FILE,
    load_sync_state,
    local_md5,
    save_sync_state,
    slugify,
)


def test_parse_folder_ref_accepts_raw_id_and_urls():
    fid = "1AbC_dEf-123xyz"
    assert parse_folder_ref(fid) == fid
    assert parse_folder_ref(f"https://drive.google.com/drive/folders/{fid}") == fid
    assert parse_folder_ref(f"https://drive.google.com/drive/u/0/folders/{fid}?usp=sharing") == fid
    with pytest.raises(ValueError, match="not a Drive folder"):
        parse_folder_ref("https://drive.google.com/file/d/xyz/view")


def test_sync_state_round_trip(tmp_path: Path):
    assert load_sync_state(tmp_path) is None
    state = {"folder_id": "f1", "folder_name": "invoices", "pulled_at": "2026-07-02T00:00:00Z",
             "docs_folder_id": "d1", "gt_folder_id": "g1",
             "files": {"docs/a.txt": {"id": "x", "md5": "m", "size": 3}}}
    save_sync_state(tmp_path, state)
    assert json.loads((tmp_path / SYNC_FILE).read_text()) == state
    assert load_sync_state(tmp_path) == state


def test_local_md5_and_slugify(tmp_path: Path):
    p = tmp_path / "f.txt"
    p.write_bytes(b"hello")
    assert local_md5(p) == "5d41402abc4b2a76b9719d911017c592"
    assert slugify("Invoice 001 (Final).PDF") == "invoice-001-final-.pdf".replace("-.", ".")  # see impl
```

Note: pin `slugify` exactly in the implementation and make this assertion literal — the rule is: lowercase, spaces/runs of non `[a-z0-9._-]` → single `-`, strip leading/trailing `-`. So `slugify("Invoice 001 (Final)")` == `"invoice-001-final"`. Use that literal form in the test (no `.replace` tricks):

```python
def test_local_md5_and_slugify(tmp_path: Path):
    p = tmp_path / "f.txt"
    p.write_bytes(b"hello")
    assert local_md5(p) == "5d41402abc4b2a76b9719d911017c592"
    assert slugify("Invoice 001 (Final)") == "invoice-001-final"
    assert slugify("already-good_name.2") == "already-good_name.2"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_drive_sync.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'ezpz.remotes'`

- [ ] **Step 3: Implement**

```python
# src/ezpz/remotes/__init__.py
"""Sync remotes. Drive is a sync source/target for dataset files — never a runtime dependency."""
```

```python
# src/ezpz/remotes/gdrive.py
"""Google Drive transport: OAuth + a thin client. ALL Drive API calls live here.

The SDK (`.[gdrive]` extra) is imported lazily so this module always imports."""
from __future__ import annotations

import re

_FOLDER_URL = re.compile(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]+)")


def parse_folder_ref(ref: str) -> str:
    """Accept a raw folder id or a drive.google.com folder URL; return the folder id."""
    if "://" not in ref and "/" not in ref:
        return ref
    m = _FOLDER_URL.search(ref)
    if not m:
        raise ValueError(f"not a Drive folder id or folder URL: {ref}")
    return m.group(1)
```

```python
# src/ezpz/remotes/sync.py
"""Pure Drive<->dataset sync logic. Talks to a client object (duck-typed) — no SDK here."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SYNC_FILE = ".drive.json"


def load_sync_state(dataset_dir: Path) -> dict | None:
    p = dataset_dir / SYNC_FILE
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_sync_state(dataset_dir: Path, state: dict) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / SYNC_FILE).write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def local_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def slugify(stem: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-")
```

```toml
# pyproject.toml — add INSIDE [project.optional-dependencies], after the llamaindex line:
gdrive = ["google-api-python-client>=2.100", "google-auth-oauthlib>=1.2"]  # `ezpz drive` sync
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_drive_sync.py -q` → PASS. Then `.venv/bin/ruff check` → clean.

- [ ] **Step 5: Commit**

```bash
git add src/ezpz/remotes tests/test_drive_sync.py pyproject.toml
git commit -m "feat(drive): remotes scaffold — folder-ref parsing, sync-state IO, gdrive extra"
```

---

### Task 2: DriveClient (lazy SDK, OAuth, injectable service)

**Files:**
- Modify: `src/ezpz/remotes/gdrive.py`
- Test: `tests/test_drive_sync.py` (append)

**Interfaces:**
- Consumes: `parse_folder_ref` (Task 1).
- Produces (later tasks call these on ANY duck-typed client):
  `DriveClient.connect(credentials_env: str = "EZPZ_GDRIVE_CREDENTIALS") -> DriveClient`;
  `resolve_folder(ref: str) -> dict` (`{"id", "name"}`);
  `list_tree(folder_id: str) -> dict[str, dict]` (relpath → `{"id","md5","size","mime"}`; md5 `None` for Google-native files);
  `download(file_id: str) -> bytes`; `upload_new(folder_id: str, name: str, data: bytes, mime: str = "application/octet-stream") -> dict` (`{"id","md5"}`);
  `update(file_id: str, data: bytes) -> dict` (`{"id","md5"}`); `file_md5(file_id: str) -> str | None`;
  `ensure_subfolder(folder_id: str, name: str) -> str`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_drive_sync.py`)

```python
import sys
import types

from ezpz.remotes.gdrive import DriveClient


def test_connect_without_credentials_env_is_actionable(monkeypatch):
    monkeypatch.delenv("EZPZ_GDRIVE_CREDENTIALS", raising=False)
    with pytest.raises(RuntimeError, match="EZPZ_GDRIVE_CREDENTIALS"):
        DriveClient.connect()


def test_connect_without_extra_names_the_install(monkeypatch, tmp_path):
    creds = tmp_path / "client.json"
    creds.write_text("{}")
    monkeypatch.setenv("EZPZ_GDRIVE_CREDENTIALS", str(creds))
    for mod in list(sys.modules):
        if mod.startswith(("googleapiclient", "google_auth_oauthlib", "google.oauth2")):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setitem(sys.modules, "googleapiclient", None)  # force ImportError path
    with pytest.raises(RuntimeError, match=r"ezpz\[gdrive\]"):
        DriveClient.connect()


def test_connect_runs_flow_and_caches_token_0600(monkeypatch, tmp_path):
    creds = tmp_path / "client.json"
    creds.write_text("{}")
    monkeypatch.setenv("EZPZ_GDRIVE_CREDENTIALS", str(creds))
    monkeypatch.setattr("ezpz.remotes.gdrive._token_path", lambda: tmp_path / "tok.json")

    class FakeCreds:
        valid, expired, refresh_token = True, False, None
        def to_json(self):
            return '{"token": "t"}'

    flow_mod = types.ModuleType("google_auth_oauthlib.flow")
    class InstalledAppFlow:
        @classmethod
        def from_client_secrets_file(cls, path, scopes):
            assert scopes == ["https://www.googleapis.com/auth/drive"]
            return cls()
        def run_local_server(self, port=0):
            return FakeCreds()
    flow_mod.InstalledAppFlow = InstalledAppFlow

    oauth_pkg = types.ModuleType("google_auth_oauthlib"); oauth_pkg.flow = flow_mod
    creds_mod = types.ModuleType("google.oauth2.credentials")
    class Credentials:
        @classmethod
        def from_authorized_user_file(cls, path, scopes):
            raise FileNotFoundError  # no cached token yet -> flow runs
    creds_mod.Credentials = Credentials
    disc_mod = types.ModuleType("googleapiclient.discovery")
    disc_mod.build = lambda *a, **k: object()
    gapi_pkg = types.ModuleType("googleapiclient"); gapi_pkg.discovery = disc_mod

    for name, m in {"google_auth_oauthlib": oauth_pkg, "google_auth_oauthlib.flow": flow_mod,
                    "google.oauth2.credentials": creds_mod,
                    "googleapiclient": gapi_pkg, "googleapiclient.discovery": disc_mod}.items():
        monkeypatch.setitem(sys.modules, name, m)

    client = DriveClient.connect()
    tok = tmp_path / "tok.json"
    assert isinstance(client, DriveClient)
    assert tok.read_text() == '{"token": "t"}'
    assert (tok.stat().st_mode & 0o777) == 0o600
```

(The `google.oauth2.credentials` injection needs parent packages present; if `google` isn't importable in the venv, register stub parents `google` / `google.oauth2` the same way — mirror how `tests/test_openai_compatible.py` fakes an SDK.)

- [ ] **Step 2: Run to verify failure** — `.venv/bin/python -m pytest tests/test_drive_sync.py -q` → FAIL (`ImportError: cannot import name 'DriveClient'`).

- [ ] **Step 3: Implement** (append to `src/ezpz/remotes/gdrive.py`)

```python
import io
import json
import os
from pathlib import Path
from typing import Any

SCOPES = ["https://www.googleapis.com/auth/drive"]
_FOLDER_MIME = "application/vnd.google-apps.folder"


def _token_path() -> Path:
    return Path(os.environ.get("EZPZ_HOME", str(Path.home() / ".ezpz"))) / "gdrive_token.json"


def _load_credentials(credentials_env: str) -> Any:
    """OAuth installed-app flow; token cached (0600) and refreshed. Lazy SDK imports."""
    secrets = os.environ.get(credentials_env)
    if not secrets:
        raise RuntimeError(
            f"{credentials_env} is not set. Create an OAuth client (Desktop app) in Google Cloud "
            f"Console, download the client-secrets JSON, and export {credentials_env}=/path/to/it."
        )
    try:
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as e:
        raise RuntimeError("Google Drive support needs the extra: pip install 'ezpz[gdrive]'") from e

    tok = _token_path()
    creds = None
    try:
        creds = Credentials.from_authorized_user_file(str(tok), SCOPES)
    except (FileNotFoundError, ValueError):
        pass
    if creds is not None and not creds.valid and creds.expired and creds.refresh_token:
        from google.auth.transport.requests import Request
        creds.refresh(Request())
    if creds is None or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(secrets, SCOPES)
        creds = flow.run_local_server(port=0)
    tok.parent.mkdir(parents=True, exist_ok=True)
    tok.write_text(creds.to_json())
    tok.chmod(0o600)
    return creds


class DriveClient:
    """Every Drive API call lives here. `service` is injectable for tests."""

    def __init__(self, service: Any):
        self._svc = service

    @classmethod
    def connect(cls, credentials_env: str = "EZPZ_GDRIVE_CREDENTIALS") -> "DriveClient":
        creds = _load_credentials(credentials_env)
        try:
            from googleapiclient.discovery import build
        except ImportError as e:
            raise RuntimeError("Google Drive support needs the extra: pip install 'ezpz[gdrive]'") from e
        return cls(build("drive", "v3", credentials=creds))

    def resolve_folder(self, ref: str) -> dict:
        fid = parse_folder_ref(ref)
        meta = self._svc.files().get(fileId=fid, fields="id,name,mimeType",
                                     supportsAllDrives=True).execute()
        if meta.get("mimeType") != _FOLDER_MIME:
            raise ValueError(f"{ref} is not a folder")
        return {"id": meta["id"], "name": meta["name"]}

    def _children(self, folder_id: str) -> list[dict]:
        out, token = [], None
        while True:
            resp = self._svc.files().list(
                q=f"'{folder_id}' in parents and trashed=false",
                fields="nextPageToken,files(id,name,mimeType,md5Checksum,size)",
                pageToken=token, pageSize=1000,
                includeItemsFromAllDrives=True, supportsAllDrives=True,
            ).execute()
            out.extend(resp.get("files", []))
            token = resp.get("nextPageToken")
            if not token:
                return out

    def list_tree(self, folder_id: str) -> dict[str, dict]:
        """relpath -> {id, md5, size, mime}; recurses subfolders; md5 None for Google-native."""
        tree: dict[str, dict] = {}
        stack: list[tuple[str, str]] = [(folder_id, "")]
        while stack:
            fid, prefix = stack.pop()
            for f in self._children(fid):
                rel = f"{prefix}{f['name']}"
                if f.get("mimeType") == _FOLDER_MIME:
                    stack.append((f["id"], f"{rel}/"))
                else:
                    tree[rel] = {"id": f["id"], "md5": f.get("md5Checksum"),
                                 "size": int(f.get("size", 0)), "mime": f.get("mimeType")}
        return tree

    def download(self, file_id: str) -> bytes:
        from googleapiclient.http import MediaIoBaseDownload
        buf = io.BytesIO()
        dl = MediaIoBaseDownload(buf, self._svc.files().get_media(fileId=file_id))
        done = False
        while not done:
            _, done = dl.next_chunk()
        return buf.getvalue()

    def _media(self, data: bytes, mime: str):
        from googleapiclient.http import MediaIoBaseUpload
        return MediaIoBaseUpload(io.BytesIO(data), mimetype=mime, resumable=False)

    def upload_new(self, folder_id: str, name: str, data: bytes,
                   mime: str = "application/octet-stream") -> dict:
        meta = self._svc.files().create(
            body={"name": name, "parents": [folder_id]},
            media_body=self._media(data, mime), fields="id,md5Checksum",
            supportsAllDrives=True).execute()
        return {"id": meta["id"], "md5": meta.get("md5Checksum")}

    def update(self, file_id: str, data: bytes) -> dict:
        meta = self._svc.files().update(
            fileId=file_id, media_body=self._media(data, "application/octet-stream"),
            fields="id,md5Checksum", supportsAllDrives=True).execute()
        return {"id": meta["id"], "md5": meta.get("md5Checksum")}

    def file_md5(self, file_id: str) -> str | None:
        meta = self._svc.files().get(fileId=file_id, fields="md5Checksum",
                                     supportsAllDrives=True).execute()
        return meta.get("md5Checksum")

    def ensure_subfolder(self, folder_id: str, name: str) -> str:
        for f in self._children(folder_id):
            if f["name"] == name and f.get("mimeType") == _FOLDER_MIME:
                return f["id"]
        meta = self._svc.files().create(
            body={"name": name, "parents": [folder_id], "mimeType": _FOLDER_MIME},
            fields="id", supportsAllDrives=True).execute()
        return meta["id"]
```

(`json` import is used by later tasks' callers, not here — drop it if ruff flags unused.)

- [ ] **Step 4: Run tests + ruff** — `.venv/bin/python -m pytest tests/test_drive_sync.py -q` → PASS; `.venv/bin/ruff check` → clean. Also prove the no-extra import invariant: `.venv/bin/python -c "import ezpz.remotes.gdrive, ezpz.remotes.sync; print('ok')"` → `ok` (venv has no google SDK).

- [ ] **Step 5: Commit**

```bash
git add src/ezpz/remotes/gdrive.py tests/test_drive_sync.py
git commit -m "feat(drive): DriveClient — lazy-SDK OAuth transport with injectable service"
```

---

### Task 3: `pull_dataset` — download, manifest merge, skip-local-modified, prune

**Files:**
- Modify: `src/ezpz/remotes/sync.py`
- Test: `tests/test_drive_sync.py` (append; add the shared `FakeDrive` here)

**Interfaces:**
- Consumes: Task 1 helpers; any client with Task 2's method set.
- Produces: `pull_dataset(client, datasets_root: Path, folder_ref: str, dataset_name: str | None = None, force: bool = False, prune: bool = False) -> dict` — summary
  `{"dataset", "new": [...], "updated": [...], "unchanged": [...], "skipped_local_modified": [...], "ignored": [...], "gone_remote": [...], "pruned": [...]}` (lists of relpaths).
  Also `read_manifest(dataset_dir) -> dict[str, dict]` and `write_manifest(dataset_dir, recs: dict[str, dict]) -> None` used by tests.

- [ ] **Step 1: Write the failing tests** (append; `FakeDrive` is the shared test double for Tasks 3–5)

```python
import hashlib


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


class FakeDrive:
    """Dict-backed stand-in for DriveClient. Tree: relpath -> bytes (md5 derived)."""

    def __init__(self, folder_id="root1", name="invoices_v1", tree=None):
        self.folder = {"id": folder_id, "name": name}
        self.tree: dict[str, bytes] = dict(tree or {})       # relpath -> content
        self.ids: dict[str, str] = {p: f"id-{p}" for p in self.tree}
        self.uploads: list[tuple[str, str]] = []             # (folder_id, name)
        self.updates: list[str] = []                          # file_ids
        self.subfolders: dict[str, str] = {"docs": "fld-docs", "ground_truth": "fld-gt"}

    def resolve_folder(self, ref):
        return dict(self.folder)

    def list_tree(self, folder_id):
        return {p: {"id": self.ids[p], "md5": _md5(b), "size": len(b), "mime": "text/plain"}
                for p, b in self.tree.items()}

    def download(self, file_id):
        for p, i in self.ids.items():
            if i == file_id:
                return self.tree[p]
        raise KeyError(file_id)

    def file_md5(self, file_id):
        for p, i in self.ids.items():
            if i == file_id:
                return _md5(self.tree[p])
        return None

    def update(self, file_id, data):
        for p, i in self.ids.items():
            if i == file_id:
                self.tree[p] = data
                self.updates.append(file_id)
                return {"id": file_id, "md5": _md5(data)}
        raise KeyError(file_id)

    def upload_new(self, folder_id, name, data, mime="application/octet-stream"):
        rel = {"fld-docs": "docs/", "fld-gt": "ground_truth/"}.get(folder_id, f"{folder_id}/") + name
        self.tree[rel] = data
        self.ids[rel] = f"id-{rel}"
        self.uploads.append((folder_id, name))
        return {"id": self.ids[rel], "md5": _md5(data)}

    def ensure_subfolder(self, folder_id, name):
        return self.subfolders.setdefault(name, f"fld-{name}")


GT1 = b'{"fields": {"invoice_number": "INV-001"}}'


def _fake(tree=None):
    return FakeDrive(tree=tree or {
        "docs/inv-001.txt": b"Invoice INV-001 total 219.00",
        "docs/inv 002 FINAL.pdf": b"%PDF-fake",
        "ground_truth/inv-001.json": GT1,
        "notes.md": b"ignore me",
    })


def test_pull_materializes_dataset_and_manifest(tmp_path):
    from ezpz.remotes.sync import load_sync_state, pull_dataset, read_manifest
    drive = _fake()
    s = pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    assert (ddir / "docs/inv-001.txt").read_bytes() == b"Invoice INV-001 total 219.00"
    assert (ddir / "ground_truth/inv-001.json").read_bytes() == GT1
    assert sorted(s["new"]) == ["docs/inv 002 FINAL.pdf", "docs/inv-001.txt",
                                "ground_truth/inv-001.json"]
    assert s["ignored"] == ["notes.md"]
    recs = read_manifest(ddir)
    assert recs["docs/inv-001.txt"]["slug"] == "inv-001"
    assert recs["docs/inv-001.txt"]["ground_truth_path"] == "ground_truth/inv-001.json"
    assert recs["docs/inv 002 FINAL.pdf"]["slug"] == "inv-002-final"
    assert "ground_truth_path" not in recs["docs/inv 002 FINAL.pdf"]  # unlabeled
    state = load_sync_state(ddir)
    assert state["folder_id"] == "root1" and "docs/inv-001.txt" in state["files"]


def test_repull_preserves_manifest_and_skips_local_modified(tmp_path):
    from ezpz.remotes.sync import pull_dataset, read_manifest, write_manifest
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    recs = read_manifest(ddir)
    recs["docs/inv-001.txt"]["tags"] = ["clean"]          # user enrichment survives re-pull
    recs["docs/inv-001.txt"]["slug"] = "my-invoice"
    write_manifest(ddir, recs)
    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {"invoice_number": "FIXED"}}')
    drive.tree["ground_truth/inv-001.json"] = b'{"fields": {"invoice_number": "REMOTE"}}'
    drive.tree["docs/inv-003.txt"] = b"new doc"
    drive.ids["docs/inv-003.txt"] = "id-docs/inv-003.txt"

    s = pull_dataset(drive, tmp_path, "root1")
    assert s["skipped_local_modified"] == ["ground_truth/inv-001.json"]
    assert (ddir / "ground_truth/inv-001.json").read_bytes().endswith(b'"FIXED"}}')  # untouched
    assert "docs/inv-003.txt" in s["new"]
    recs2 = read_manifest(ddir)
    assert recs2["docs/inv-001.txt"]["tags"] == ["clean"]
    assert recs2["docs/inv-001.txt"]["slug"] == "my-invoice"

    s3 = pull_dataset(drive, tmp_path, "root1", force=True)
    assert "ground_truth/inv-001.json" in s3["updated"]
    assert (ddir / "ground_truth/inv-001.json").read_bytes().endswith(b'"REMOTE"}}')


def test_prune_reports_then_deletes_only_unmodified(tmp_path):
    from ezpz.remotes.sync import pull_dataset, read_manifest
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    del drive.tree["docs/inv 002 FINAL.pdf"], drive.ids["docs/inv 002 FINAL.pdf"]

    s = pull_dataset(drive, tmp_path, "root1")            # no --prune: report only
    assert s["gone_remote"] == ["docs/inv 002 FINAL.pdf"]
    assert (ddir / "docs/inv 002 FINAL.pdf").exists()

    s2 = pull_dataset(drive, tmp_path, "root1", prune=True)
    assert s2["pruned"] == ["docs/inv 002 FINAL.pdf"]
    assert not (ddir / "docs/inv 002 FINAL.pdf").exists()
    assert "docs/inv 002 FINAL.pdf" not in read_manifest(ddir)
```

- [ ] **Step 2: Run to verify failure** — `ImportError: cannot import name 'pull_dataset'`.

- [ ] **Step 3: Implement** (append to `src/ezpz/remotes/sync.py`)

```python
from datetime import datetime, timezone
from typing import Any

_SYNC_DIRS = ("docs/", "ground_truth/")


def read_manifest(dataset_dir: Path) -> dict[str, dict]:
    """manifest.jsonl -> {path: record}. Missing file -> {}."""
    mf = dataset_dir / "manifest.jsonl"
    if not mf.exists():
        return {}
    recs: dict[str, dict] = {}
    for line in mf.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            recs[rec["path"]] = rec
    return recs


def write_manifest(dataset_dir: Path, recs: dict[str, dict]) -> None:
    lines = [json.dumps(recs[p]) for p in sorted(recs)]
    (dataset_dir / "manifest.jsonl").write_text("\n".join(lines) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pull_dataset(client: Any, datasets_root: Path, folder_ref: str,
                 dataset_name: str | None = None, force: bool = False,
                 prune: bool = False) -> dict:
    """Materialize a Drive folder (docs/ + ground_truth/) into datasets/<name>/.

    Never overwrites a locally-modified file without force; deletions only with prune
    (and only when the local copy is unmodified vs its pulled md5)."""
    folder = client.resolve_folder(folder_ref)
    name = dataset_name or slugify(folder["name"])
    ddir = datasets_root / name
    old_state = load_sync_state(ddir) or {"files": {}}
    remote = client.list_tree(folder["id"])

    summary: dict[str, Any] = {"dataset": name, "new": [], "updated": [], "unchanged": [],
                               "skipped_local_modified": [], "ignored": [], "gone_remote": [],
                               "pruned": []}
    files_state: dict[str, dict] = {}
    for rel in sorted(remote):
        meta = remote[rel]
        if not rel.startswith(_SYNC_DIRS) or meta["md5"] is None:
            summary["ignored"].append(rel)
            continue
        local = ddir / rel
        pulled = old_state["files"].get(rel)
        if local.exists():
            lmd5 = local_md5(local)
            if lmd5 == meta["md5"]:
                summary["unchanged"].append(rel)
            elif pulled and lmd5 != pulled["md5"] and not force:
                summary["skipped_local_modified"].append(rel)
                files_state[rel] = pulled  # keep the old pin; push handles the divergence
                continue
            else:
                local.write_bytes(client.download(meta["id"]))
                summary["updated"].append(rel)
        else:
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(client.download(meta["id"]))
            summary["new"].append(rel)
        files_state[rel] = {"id": meta["id"], "md5": meta["md5"], "size": meta["size"]}

    recs = read_manifest(ddir)
    for rel in sorted(set(files_state) | set(old_state["files"])):
        if not rel.startswith("docs/"):
            continue
        in_remote = rel in remote
        if not in_remote:
            summary["gone_remote"].append(rel)
            local = ddir / rel
            pulled = old_state["files"].get(rel)
            unmodified = local.exists() and pulled and local_md5(local) == pulled["md5"]
            if prune and unmodified:
                local.unlink()
                recs.pop(rel, None)
                summary["gone_remote"].remove(rel)
                summary["pruned"].append(rel)
            continue
        rec = recs.get(rel) or {"slug": slugify(Path(rel).stem), "path": rel}
        gt_rel = f"ground_truth/{Path(rel).stem}.json"
        if gt_rel in remote:
            rec["ground_truth_path"] = gt_rel
        recs[rel] = rec
    write_manifest(ddir, recs)

    save_sync_state(ddir, {"folder_id": folder["id"], "folder_name": folder["name"],
                           "pulled_at": _now(),
                           "docs_folder_id": client.ensure_subfolder(folder["id"], "docs"),
                           "gt_folder_id": client.ensure_subfolder(folder["id"], "ground_truth"),
                           "files": files_state})
    return summary
```

(Import `json` at the top of sync.py — already there from Task 1.)

- [ ] **Step 4: Run tests + ruff** — full file: `.venv/bin/python -m pytest tests/test_drive_sync.py -q` → PASS; `ruff check` → clean. Then the whole suite once: `.venv/bin/python -m pytest -q` → no regressions.

- [ ] **Step 5: Commit**

```bash
git add src/ezpz/remotes/sync.py tests/test_drive_sync.py
git commit -m "feat(drive): pull — materialize Drive folder into dataset with manifest merge"
```

---

### Task 4: `push_dataset` (GT drift-checked push-back + export upload) and `dataset_status`

**Files:**
- Modify: `src/ezpz/remotes/sync.py`
- Test: `tests/test_drive_sync.py` (append)

**Interfaces:**
- Consumes: Task 3's state shape (`docs_folder_id`/`gt_folder_id` present), `FakeDrive`.
- Produces:
  `push_dataset(client, dataset_dir: Path, export: tuple[str, bytes] | None = None, to_folder: str | None = None) -> dict` — summary `{"pushed": [...], "pushed_new": [...], "refused_drift": [...], "in_sync": [...], "export_uploaded": str | None}`. Raises `ValueError` if no sync state.
  `dataset_status(client, dataset_dir: Path) -> dict[str, str]` — relpath → one of `in_sync | local_modified | remote_changed | conflict | untracked_local | remote_new`.

- [ ] **Step 1: Write the failing tests** (append)

```python
def test_push_gt_drift_check_and_new_labels(tmp_path):
    from ezpz.remotes.sync import pull_dataset, push_dataset
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"

    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {"invoice_number": "FIXED"}}')
    (ddir / "ground_truth/inv-002-final.json").write_bytes(b'{"fields": {}}')  # new local label

    s = push_dataset(drive, ddir)
    assert s["pushed"] == ["ground_truth/inv-001.json"]
    assert s["pushed_new"] == ["ground_truth/inv-002-final.json"]
    assert drive.tree["ground_truth/inv-001.json"].endswith(b'"FIXED"}}')
    assert ("fld-gt", "inv-002-final.json") in [(f, n) for f, n in drive.uploads]

    s2 = push_dataset(drive, ddir)  # idempotent: everything now in sync
    assert s2["pushed"] == [] and s2["pushed_new"] == []


def test_push_refuses_remote_drift_per_file(tmp_path):
    from ezpz.remotes.sync import load_sync_state, pull_dataset, push_dataset
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {"invoice_number": "MINE"}}')
    drive.tree["ground_truth/inv-001.json"] = b'{"fields": {"invoice_number": "TEAMMATE"}}'

    s = push_dataset(drive, ddir)
    assert s["refused_drift"] == ["ground_truth/inv-001.json"]
    assert drive.tree["ground_truth/inv-001.json"].endswith(b'"TEAMMATE"}}')  # not clobbered
    assert drive.updates == []
    pinned = load_sync_state(ddir)["files"]["ground_truth/inv-001.json"]
    assert pinned["md5"] != _md5(b'{"fields": {"invoice_number": "MINE"}}')  # pin unchanged


def test_push_export_lands_in_exports_folder(tmp_path):
    from ezpz.remotes.sync import pull_dataset, push_dataset
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    s = push_dataset(drive, tmp_path / "invoices_v1",
                     export=("ezpz-export-abc123.json", b'{"run": {}}'))
    assert s["export_uploaded"] == "ezpz-export-abc123.json"
    assert ("fld-ezpz-exports", "ezpz-export-abc123.json") in drive.uploads


def test_status_classifies_all_states(tmp_path):
    from ezpz.remotes.sync import dataset_status, pull_dataset
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {"x": 1}}')      # local_modified
    (ddir / "ground_truth/inv-002-final.json").write_bytes(b"{}")                   # untracked_local
    drive.tree["docs/inv-001.txt"] = b"remote edit"                                 # remote_changed
    drive.tree["docs/inv-004.txt"] = b"brand new"                                   # remote_new
    drive.ids["docs/inv-004.txt"] = "id-docs/inv-004.txt"

    st = dataset_status(drive, ddir)
    assert st["ground_truth/inv-001.json"] == "local_modified"
    assert st["ground_truth/inv-002-final.json"] == "untracked_local"
    assert st["docs/inv-001.txt"] == "remote_changed"
    assert st["docs/inv-004.txt"] == "remote_new"
    assert st["docs/inv 002 FINAL.pdf"] == "in_sync"

    drive.tree["ground_truth/inv-001.json"] = b'{"fields": {"y": 2}}'               # both moved
    assert dataset_status(drive, ddir)["ground_truth/inv-001.json"] == "conflict"


def test_push_without_state_raises(tmp_path):
    from ezpz.remotes.sync import push_dataset
    with pytest.raises(ValueError, match="drive pull"):
        push_dataset(_fake(), tmp_path / "nope")
```

- [ ] **Step 2: Run to verify failure** — `ImportError: cannot import name 'push_dataset'`.

- [ ] **Step 3: Implement** (append to `src/ezpz/remotes/sync.py`)

```python
def push_dataset(client: Any, dataset_dir: Path,
                 export: tuple[str, bytes] | None = None,
                 to_folder: str | None = None) -> dict:
    """Upload locally-modified GT (per-file drift check) and optionally a run export.

    A file whose Drive copy changed since our pull is REFUSED (re-pull first) — never
    clobber a teammate's re-label. Source docs are pull-only by design."""
    state = load_sync_state(dataset_dir)
    if state is None:
        raise ValueError(f"{dataset_dir} has no {SYNC_FILE} — run `ezpz drive pull` first")

    summary: dict[str, Any] = {"pushed": [], "pushed_new": [], "refused_drift": [],
                               "in_sync": [], "export_uploaded": None}
    for local in sorted((dataset_dir / "ground_truth").rglob("*.json")):
        rel = str(local.relative_to(dataset_dir))
        pinned = state["files"].get(rel)
        data = local.read_bytes()
        if pinned is None:
            meta = client.upload_new(state["gt_folder_id"], local.name, data,
                                     mime="application/json")
            state["files"][rel] = {"id": meta["id"], "md5": meta["md5"], "size": len(data)}
            summary["pushed_new"].append(rel)
        elif local_md5(local) == pinned["md5"]:
            summary["in_sync"].append(rel)
        elif client.file_md5(pinned["id"]) != pinned["md5"]:
            summary["refused_drift"].append(rel)   # remote moved since our pull
        else:
            meta = client.update(pinned["id"], data)
            state["files"][rel] = {"id": pinned["id"], "md5": meta["md5"], "size": len(data)}
            summary["pushed"].append(rel)

    if export is not None:
        name, data = export
        folder_id = to_folder or client.ensure_subfolder(state["folder_id"], "ezpz-exports")
        client.upload_new(folder_id, name, data, mime="application/json")
        summary["export_uploaded"] = name

    save_sync_state(dataset_dir, state)
    return summary


def dataset_status(client: Any, dataset_dir: Path) -> dict[str, str]:
    """Three-way classification; read-only. States: in_sync | local_modified |
    remote_changed | conflict | untracked_local | remote_new."""
    state = load_sync_state(dataset_dir)
    if state is None:
        raise ValueError(f"{dataset_dir} has no {SYNC_FILE} — run `ezpz drive pull` first")
    remote = client.list_tree(state["folder_id"])

    out: dict[str, str] = {}
    local_files = {str(p.relative_to(dataset_dir))
                   for d in ("docs", "ground_truth") if (dataset_dir / d).exists()
                   for p in (dataset_dir / d).rglob("*") if p.is_file()}
    for rel in sorted(local_files | {r for r in remote if r.startswith(_SYNC_DIRS)}):
        pinned = state["files"].get(rel)
        local = dataset_dir / rel
        rmeta = remote.get(rel)
        if pinned is None:
            out[rel] = "untracked_local" if local.exists() else "remote_new"
            continue
        local_moved = local.exists() and local_md5(local) != pinned["md5"]
        remote_moved = rmeta is not None and rmeta["md5"] != pinned["md5"]
        if local_moved and remote_moved:
            out[rel] = "conflict"
        elif local_moved:
            out[rel] = "local_modified"
        elif remote_moved or rmeta is None:
            out[rel] = "remote_changed"
        else:
            out[rel] = "in_sync"
    return out
```

- [ ] **Step 4: Run tests + ruff, then the full suite once** — all green.

- [ ] **Step 5: Commit**

```bash
git add src/ezpz/remotes/sync.py tests/test_drive_sync.py
git commit -m "feat(drive): push with per-file drift refusal, export upload, three-way status"
```

---

### Task 5: CLI sub-app (`ezpz drive pull/push/status`) + docs

**Files:**
- Modify: `src/ezpz/cli/main.py` (add sub-app; no changes to existing commands)
- Modify: `CLAUDE.md` (Commands line), `README.md` (short "Google Drive sync" section)
- Test: `tests/test_drive_sync.py` (append CLI tests via Typer CliRunner)

**Interfaces:**
- Consumes: `pull_dataset`/`push_dataset`/`dataset_status` (Tasks 3–4), `DriveClient.connect` (Task 2), `store.export(run_id)` (existing).
- Produces: `drive_app` registered as `app.add_typer(drive_app, name="drive")`.

- [ ] **Step 1: Write the failing tests** (append; monkeypatch the client factory — CLI tests must not touch auth)

```python
from typer.testing import CliRunner

from ezpz.cli.main import app as cli_app


def _patch_client(monkeypatch, drive):
    import ezpz.cli.main as cli_mod
    monkeypatch.setattr(cli_mod, "_drive_client", lambda: drive)


def test_cli_drive_pull_and_status(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drive = _fake()
    _patch_client(monkeypatch, drive)
    runner = CliRunner()
    r = runner.invoke(cli_app, ["drive", "pull", "root1"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "datasets/invoices_v1/manifest.jsonl").exists()
    assert "new" in r.output and "ignored" in r.output

    r2 = runner.invoke(cli_app, ["drive", "status"])   # single-dataset default
    assert r2.exit_code == 0, r2.output
    assert "in_sync" in r2.output


def test_cli_drive_push_refusal_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drive = _fake()
    _patch_client(monkeypatch, drive)
    runner = CliRunner()
    assert runner.invoke(cli_app, ["drive", "pull", "root1"]).exit_code == 0
    gt = tmp_path / "datasets/invoices_v1/ground_truth/inv-001.json"
    gt.write_bytes(b'{"fields": {"invoice_number": "MINE"}}')
    drive.tree["ground_truth/inv-001.json"] = b'{"fields": {"invoice_number": "THEIRS"}}'
    r = runner.invoke(cli_app, ["drive", "push"])
    assert r.exit_code == 1
    assert "refused" in r.output and "re-pull" in r.output


def test_cli_drive_dataset_default_ambiguous_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_client(monkeypatch, _fake())
    for name in ("a", "b"):
        d = tmp_path / "datasets" / name
        d.mkdir(parents=True)
        (d / ".drive.json").write_text('{"folder_id": "x", "files": {}}')
    r = CliRunner().invoke(cli_app, ["drive", "status"])
    assert r.exit_code == 1
    assert "a" in r.output and "b" in r.output  # lists the candidates
```

- [ ] **Step 2: Run to verify failure** — pull exits 2 (`No such command 'drive'`).

- [ ] **Step 3: Implement** (add to `src/ezpz/cli/main.py`, near the other command defs)

```python
drive_app = typer.Typer(add_completion=False,
                        help="Sync datasets/GT with Google Drive (pull/push/status).")
app.add_typer(drive_app, name="drive")


def _drive_client():
    """Seam: tests monkeypatch this; real path is OAuth via the [gdrive] extra."""
    from ezpz.remotes.gdrive import DriveClient
    return DriveClient.connect()


def _default_drive_dataset(root: Path) -> Path:
    from ezpz.remotes.sync import SYNC_FILE
    candidates = sorted(p.parent for p in (root / "datasets").glob(f"*/{SYNC_FILE}"))
    if len(candidates) != 1:
        names = ", ".join(c.name for c in candidates) or "(none)"
        rprint(f"[red]--dataset required[/red] — candidates: {names}")
        raise typer.Exit(1)
    return candidates[0]


def _print_summary(title: str, summary: dict) -> None:
    table = Table(title=title)
    table.add_column("bucket")
    table.add_column("files")
    for key, val in summary.items():
        if isinstance(val, list) and val:
            table.add_row(key, "\n".join(val))
    rprint(table)


@drive_app.command("pull")
def drive_pull(folder: str, dataset: str = typer.Option(None, "--dataset"),
               force: bool = typer.Option(False, "--force"),
               prune: bool = typer.Option(False, "--prune")):
    """Materialize a Drive folder (docs/ + ground_truth/) into datasets/<name>/."""
    from ezpz.remotes.sync import pull_dataset
    try:
        client = _drive_client()
        summary = pull_dataset(client, Path("datasets"), folder, dataset,
                               force=force, prune=prune)
    except (RuntimeError, ValueError) as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    _print_summary(f"drive pull → datasets/{summary['dataset']}", summary)
    if summary["updated"] or summary["new"] or summary["pruned"]:
        rprint("[yellow]contents changed — bump the dataset version in experiment refs[/yellow]")
    if summary["skipped_local_modified"]:
        rprint("[yellow]locally-modified files were kept (use --force to overwrite)[/yellow]")


@drive_app.command("push")
def drive_push(dataset: str = typer.Option(None, "--dataset"),
               run: str = typer.Option(None, "--run", help="also upload this run's export JSON"),
               to: str = typer.Option(None, "--to", help="destination folder id for the export")):
    """Upload locally-modified GT (per-file drift check) and optionally a run export."""
    from ezpz.remotes.sync import push_dataset
    root = Path(".")
    ddir = (root / "datasets" / dataset) if dataset else _default_drive_dataset(root)
    export = None
    if run:
        store, _ = _store_and_cache()
        export = (f"ezpz-export-{run}.json", json.dumps(store.export(run)).encode())
    try:
        client = _drive_client()
        summary = push_dataset(client, ddir, export=export, to_folder=to)
    except (RuntimeError, ValueError) as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    _print_summary(f"drive push — {ddir.name}", summary)
    if summary["export_uploaded"]:
        rprint(f"[green]export uploaded:[/green] {summary['export_uploaded']}")
    if summary["refused_drift"]:
        rprint("[red]refused (remote changed since your pull — re-pull first)[/red]")
        raise typer.Exit(1)


@drive_app.command("status")
def drive_status(dataset: str = typer.Option(None, "--dataset")):
    """Three-way local/pulled/remote comparison. Read-only."""
    from ezpz.remotes.sync import dataset_status
    root = Path(".")
    ddir = (root / "datasets" / dataset) if dataset else _default_drive_dataset(root)
    try:
        st = dataset_status(_drive_client(), ddir)
    except (RuntimeError, ValueError) as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    table = Table(title=f"drive status — {ddir.name}")
    table.add_column("file")
    table.add_column("state")
    for rel, s in st.items():
        table.add_row(rel, s)
    rprint(table)
```

Docs (same commit):
- `CLAUDE.md` Commands line: append `· Drive sync: \`ezpz drive pull/push/status\` (extra: \`.[gdrive]\`, env \`EZPZ_GDRIVE_CREDENTIALS\`)`.
- `README.md`: a short "Google Drive sync" section — install extra, create OAuth Desktop client, export `EZPZ_GDRIVE_CREDENTIALS`, folder layout (`docs/` + `ground_truth/`), the three commands, the drift-check behavior, full-`drive`-scope note.

- [ ] **Step 4: Run CLI tests, then the FULL suite + ruff** — `.venv/bin/python -m pytest -q` all green (276 pre-existing on main + new), `ruff check` clean.

- [ ] **Step 5: Commit**

```bash
git add src/ezpz/cli/main.py tests/test_drive_sync.py CLAUDE.md README.md
git commit -m "feat(drive): ezpz drive pull/push/status CLI + docs"
```

---

## Self-review notes (already applied)

- Spec coverage: layout convention (T3 `_SYNC_DIRS` + GT-by-stem), OAuth+scope+token 0600 (T2), sync record incl. subfolder ids (T3), pull merge/skip/prune (T3), push drift-refusal + new-GT + export (T4), status five-way (T4, plus explicit `remote_new`), `--dataset` defaults (T5 `_default_drive_dataset`), version-bump reminder (T5 pull epilogue), hill-climb zero-coupling (nothing in climb/ touched), Google-native md5-None ignored (T3), errors as messages + non-zero exits (T5). Out-of-scope items untouched.
- Type consistency: client method set defined once (T2 Interfaces) and consumed identically by `FakeDrive` (T3) and sync functions (T3/T4); state schema written in T3 = read in T4/T5.
- Placeholders: none; every step carries real code/commands.
