"""Google Drive sync — pure logic tested against fakes; no network, no Google SDK."""
from __future__ import annotations

import json
import sys
import types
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
    assert slugify("Invoice 001 (Final)") == "invoice-001-final"
    assert slugify("already-good_name.2") == "already-good_name.2"


# ---------------------------------------------------------------------------
# DriveClient tests (Task 2)
# ---------------------------------------------------------------------------

# Mid-file import is safe: DriveClient has no top-level Google imports (the SDK is
# imported lazily inside methods), so importing it never pulls in the [gdrive] extra.
from ezpz.remotes.gdrive import DriveClient  # noqa: E402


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

    oauth_pkg = types.ModuleType("google_auth_oauthlib")
    oauth_pkg.flow = flow_mod
    creds_mod = types.ModuleType("google.oauth2.credentials")
    class Credentials:
        @classmethod
        def from_authorized_user_file(cls, path, scopes):
            raise FileNotFoundError  # no cached token yet -> flow runs
    creds_mod.Credentials = Credentials
    disc_mod = types.ModuleType("googleapiclient.discovery")
    disc_mod.build = lambda *a, **k: object()
    gapi_pkg = types.ModuleType("googleapiclient")
    gapi_pkg.discovery = disc_mod

    # google and google.oauth2 are not installed in this venv — register stub parents
    # so that "from google.oauth2.credentials import Credentials" can resolve the dotted name
    google_pkg = types.ModuleType("google")
    google_oauth2_pkg = types.ModuleType("google.oauth2")
    google_pkg.oauth2 = google_oauth2_pkg  # type: ignore[attr-defined]

    for name, m in {
        "google": google_pkg,
        "google.oauth2": google_oauth2_pkg,
        "google_auth_oauthlib": oauth_pkg,
        "google_auth_oauthlib.flow": flow_mod,
        "google.oauth2.credentials": creds_mod,
        "googleapiclient": gapi_pkg,
        "googleapiclient.discovery": disc_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, m)

    client = DriveClient.connect()
    tok = tmp_path / "tok.json"
    assert isinstance(client, DriveClient)
    assert tok.read_text() == '{"token": "t"}'
    assert (tok.stat().st_mode & 0o777) == 0o600


def test_download_passes_supports_all_drives(monkeypatch):
    """Shared-drive files 404 without supportsAllDrives=True on get_media."""
    captured: dict = {}

    class FakeFiles:
        def get_media(self, **kwargs):
            captured.update(kwargs)
            return object()  # opaque request handed to MediaIoBaseDownload

    class FakeService:
        def files(self):
            return FakeFiles()

    http_mod = types.ModuleType("googleapiclient.http")

    class MediaIoBaseDownload:
        def __init__(self, buf, request):
            self._buf = buf

        def next_chunk(self):
            self._buf.write(b"payload")
            return None, True

    http_mod.MediaIoBaseDownload = MediaIoBaseDownload
    gapi_pkg = types.ModuleType("googleapiclient")
    gapi_pkg.http = http_mod
    monkeypatch.setitem(sys.modules, "googleapiclient", gapi_pkg)
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http_mod)

    data = DriveClient(FakeService()).download("file-1")
    assert data == b"payload"
    assert captured["fileId"] == "file-1"
    assert captured.get("supportsAllDrives") is True


# ---------------------------------------------------------------------------
# pull_dataset tests (Task 3) — FakeDrive shared test double for Tasks 3-5
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


class FakeDrive:
    """Dict-backed stand-in for DriveClient. Tree: relpath -> bytes (md5 derived)."""

    def __init__(self, folder_id="root1", name="invoices_v1", tree=None,
                 fail_paths=None, duplicate_paths=None):
        self.folder = {"id": folder_id, "name": name}
        self.tree: dict[str, bytes] = dict(tree or {})
        self.ids: dict[str, str] = {p: f"id-{p}" for p in self.tree}
        self.uploads: list[tuple[str, str]] = []
        self.updates: list[str] = []
        self.subfolders: dict[str, str] = {"docs": "fld-docs", "ground_truth": "fld-gt"}
        self.fail_paths: set[str] = set(fail_paths or [])       # F1
        self.ensured: list[str] = []                              # F4
        self.duplicate_paths: set[str] = set(duplicate_paths or [])  # F6

    def resolve_folder(self, ref):
        return dict(self.folder)

    def find_subfolder(self, folder_id, name):
        """Read-only: return subfolder id or None (never creates)."""
        return self.subfolders.get(name)

    def list_tree(self, folder_id):
        result = {}
        for p, b in self.tree.items():
            if p in self.duplicate_paths:
                result[p] = {"id": None, "md5": None, "size": 0, "mime": None, "duplicate": True}
            else:
                result[p] = {"id": self.ids[p], "md5": _md5(b), "size": len(b), "mime": "text/plain"}
        return result

    def download(self, file_id):
        for p, i in self.ids.items():
            if i == file_id:
                if p in self.fail_paths:
                    raise RuntimeError("boom")
                return self.tree[p]
        raise KeyError(file_id)

    def file_md5(self, file_id):
        for p, i in self.ids.items():
            if i == file_id:
                if p in self.fail_paths:
                    raise RuntimeError("boom")
                return _md5(self.tree[p])
        return None

    def update(self, file_id, data):
        for p, i in self.ids.items():
            if i == file_id:
                if p in self.fail_paths:
                    raise RuntimeError("boom")
                self.tree[p] = data
                self.updates.append(file_id)
                return {"id": file_id, "md5": _md5(data)}
        raise KeyError(file_id)

    def upload_new(self, folder_id, name, data, mime="application/octet-stream"):
        prefix = {"fld-docs": "docs/", "fld-gt": "ground_truth/"}.get(folder_id, f"{folder_id}/")
        rel = prefix + name
        if rel in self.fail_paths:
            raise RuntimeError("boom")
        self.tree[rel] = data
        self.ids[rel] = f"id-{rel}"
        self.uploads.append((folder_id, name))
        return {"id": self.ids[rel], "md5": _md5(data)}

    def ensure_subfolder(self, folder_id, name):
        self.ensured.append(name)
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


# ---------------------------------------------------------------------------
# Correction regression tests
# ---------------------------------------------------------------------------


def test_gone_remote_pin_survives_for_later_prune(tmp_path):
    """Regression: a no-prune pull must retain the gone-remote pin so a subsequent
    prune pull can still verify 'unmodified vs pulled md5' and delete the file."""
    from ezpz.remotes.sync import load_sync_state, pull_dataset
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    # Remove a doc (and its GT) from remote
    del drive.tree["docs/inv-001.txt"], drive.ids["docs/inv-001.txt"]
    del drive.tree["ground_truth/inv-001.json"], drive.ids["ground_truth/inv-001.json"]

    # Middle pull: no prune -> pin must be retained in .drive.json
    s1 = pull_dataset(drive, tmp_path, "root1")
    assert "docs/inv-001.txt" in s1["gone_remote"]
    state = load_sync_state(ddir)
    assert "docs/inv-001.txt" in state["files"], "pin must survive no-prune gone_remote pull"

    # Third pull: prune=True -> still prunes because pin was retained
    s2 = pull_dataset(drive, tmp_path, "root1", prune=True)
    assert "docs/inv-001.txt" in s2["pruned"]
    assert not (ddir / "docs/inv-001.txt").exists()


def test_gone_gt_prune_clears_ground_truth_path(tmp_path):
    """Regression: when a GT file is pruned, its doc's manifest ground_truth_path key is dropped."""
    from ezpz.remotes.sync import pull_dataset, read_manifest
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    recs = read_manifest(ddir)
    assert recs["docs/inv-001.txt"]["ground_truth_path"] == "ground_truth/inv-001.json"

    # Remove GT file from remote
    del drive.tree["ground_truth/inv-001.json"], drive.ids["ground_truth/inv-001.json"]

    # No-prune: GT reported as gone, pin retained, local file untouched
    s = pull_dataset(drive, tmp_path, "root1")
    assert "ground_truth/inv-001.json" in s["gone_remote"]
    assert (ddir / "ground_truth/inv-001.json").exists()

    # Prune: GT deleted, ground_truth_path cleared from doc's manifest record
    s2 = pull_dataset(drive, tmp_path, "root1", prune=True)
    assert "ground_truth/inv-001.json" in s2["pruned"]
    assert not (ddir / "ground_truth/inv-001.json").exists()
    recs2 = read_manifest(ddir)
    assert "ground_truth_path" not in recs2.get("docs/inv-001.txt", {})


# ---------------------------------------------------------------------------
# push_dataset and dataset_status tests (Task 4)
# ---------------------------------------------------------------------------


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


def test_push_docs_only_dataset_without_gt_dir(tmp_path):
    """Regression: pushing a docs-only dataset (no ground_truth/ dir after pull)
    must not raise, and an export upload must still work in that scenario."""
    from ezpz.remotes.sync import pull_dataset, push_dataset
    drive = FakeDrive(tree={"docs/inv-001.txt": b"doc only, no labels yet"})
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    assert not (ddir / "ground_truth").exists()

    s = push_dataset(drive, ddir, export=("ezpz-export-x.json", b'{"run": {}}'))
    assert s["pushed"] == [] and s["pushed_new"] == [] and s["refused_drift"] == []
    assert s["export_uploaded"] == "ezpz-export-x.json"
    assert ("fld-ezpz-exports", "ezpz-export-x.json") in drive.uploads


# ---------------------------------------------------------------------------
# CLI tests (Task 5) — monkeypatch _drive_client; no auth/network
# ---------------------------------------------------------------------------

from typer.testing import CliRunner  # noqa: E402

from ezpz.cli.main import app as cli_app  # noqa: E402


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


# ---- F1: per-file error containment ----

def test_pull_per_file_error_containment(tmp_path):
    """A failing download does not abort pull; manifest + state always written."""
    from ezpz.remotes.sync import load_sync_state, pull_dataset
    drive = FakeDrive(
        tree={
            "docs/inv-001.txt": b"doc ok",
            "docs/inv-002.txt": b"doc fail",
            "ground_truth/inv-001.json": b'{"fields": {}}',
        },
        fail_paths={"docs/inv-002.txt"},
    )
    s = pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    assert (ddir / "docs/inv-001.txt").exists()
    assert not (ddir / "docs/inv-002.txt").exists()
    assert any("inv-002.txt" in f for f, _ in s["failed"])
    assert (ddir / "manifest.jsonl").exists()
    state = load_sync_state(ddir)
    assert state is not None
    assert "docs/inv-001.txt" in state["files"]
    assert "docs/inv-002.txt" not in state["files"]


def test_push_per_file_error_containment(tmp_path):
    """A failing upload does not abort push; state saved with successful pins."""
    from ezpz.remotes.sync import load_sync_state, pull_dataset, push_dataset
    drive = FakeDrive(tree={
        "docs/inv-001.txt": b"doc",
        "ground_truth/inv-001.json": b'{"fields": {}}',
    })
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    # modify existing GT (will go through update path)
    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {"x": "y"}}')
    # new GT (will go through upload_new path) — will succeed
    (ddir / "ground_truth/inv-002.json").write_bytes(b'{"fields": {}}')
    drive.fail_paths.add("ground_truth/inv-001.json")

    s = push_dataset(drive, ddir)
    assert "ground_truth/inv-002.json" in s["pushed_new"]
    assert any("inv-001.json" in f for f, _ in s["failed"])
    state = load_sync_state(ddir)
    assert "ground_truth/inv-002.json" in state["files"]


def test_push_failed_file_pushed_on_retry(tmp_path):
    """Previously-failed file (no stale pin) is uploaded on next push after failure cleared."""
    from ezpz.remotes.sync import pull_dataset, push_dataset
    drive = FakeDrive(tree={"docs/inv-001.txt": b"doc",
                            "ground_truth/inv-001.json": b'{"fields": {}}'})
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {"x": "y"}}')
    drive.fail_paths.add("ground_truth/inv-001.json")
    s1 = push_dataset(drive, ddir)
    assert any("inv-001.json" in f for f, _ in s1["failed"])

    drive.fail_paths.discard("ground_truth/inv-001.json")
    s2 = push_dataset(drive, ddir)
    assert ("ground_truth/inv-001.json" in s2["pushed"] or
            "ground_truth/inv-001.json" in s2["pushed_new"])


def test_push_drift_check_error_contained_and_pins_persist(tmp_path):
    """F1 residual: a transient error on the file_md5 drift-check GET must not abort
    push. It routes to summary["failed"], other files still push AND pin (state saved),
    and once the failure clears the file updates in place (no duplicate upload)."""
    from ezpz.remotes.sync import load_sync_state, pull_dataset, push_dataset
    drive = FakeDrive(tree={
        "docs/inv-001.txt": b"doc-a",
        "docs/inv-002.txt": b"doc-b",
        "ground_truth/inv-001.json": b'{"fields": {"a": 1}}',
        "ground_truth/inv-002.json": b'{"fields": {"b": 1}}',
    })
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    # Both GT files edited locally -> both take the update path (pinned, md5 differs).
    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {"a": 2}}')
    (ddir / "ground_truth/inv-002.json").write_bytes(b'{"fields": {"b": 2}}')
    # inv-001's drift-check GET blows up; inv-002 pushes cleanly.
    drive.fail_paths.add("ground_truth/inv-001.json")

    s = push_dataset(drive, ddir)
    assert s["pushed"] == ["ground_truth/inv-002.json"]        # clean file pushed
    assert any("inv-001.json" in f for f, _ in s["failed"])    # failing file contained
    assert drive.tree["ground_truth/inv-001.json"] == b'{"fields": {"a": 1}}'  # not clobbered

    # save_sync_state ran despite the failure: the clean file's NEW pin persisted.
    state = load_sync_state(ddir)
    assert state["files"]["ground_truth/inv-002.json"]["md5"] == _md5(b'{"fields": {"b": 2}}')
    # The failed file kept its OLD pin (no stale/lost pin).
    assert state["files"]["ground_truth/inv-001.json"]["md5"] == _md5(b'{"fields": {"a": 1}}')

    # Second push once the failure clears: the file UPDATES in place — no duplicate upload.
    drive.fail_paths.discard("ground_truth/inv-001.json")
    uploads_before = list(drive.uploads)
    s2 = push_dataset(drive, ddir)
    assert s2["pushed"] == ["ground_truth/inv-001.json"]
    assert s2["pushed_new"] == []
    assert drive.uploads == uploads_before  # no new upload_new -> no duplicate GT created


# ---- F2: empty first pull ----

def test_pull_empty_drive_no_crash(tmp_path):
    """Pulling a folder with no sync-dir files must not raise."""
    from ezpz.remotes.sync import load_sync_state, pull_dataset
    drive = FakeDrive(tree={"notes.md": b"ignore me"})
    s = pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    assert s["ignored"] == ["notes.md"]
    assert (ddir / "manifest.jsonl").exists()
    assert load_sync_state(ddir) is not None


# ---- F3: bad run id ----

def test_cli_push_run_bad_id_exits_nonzero(tmp_path, monkeypatch):
    """drive push --run nonexistent → exit 1, message mentions run id."""
    monkeypatch.chdir(tmp_path)
    drive = _fake()
    _patch_client(monkeypatch, drive)
    runner = CliRunner()
    runner.invoke(cli_app, ["drive", "pull", "root1"])

    import ezpz.cli.main as cli_mod

    class _FakeStore:
        def init_db(self): pass
        def export(self, run_id): raise KeyError(run_id)

    monkeypatch.setattr(cli_mod, "_store_and_cache", lambda: (_FakeStore(), None))
    r = runner.invoke(cli_app, ["drive", "push", "--run", "nonexistent"])
    assert r.exit_code == 1
    assert "nonexistent" in r.output


# ---- F4: pull read-only ----

def test_pull_never_calls_ensure_subfolder(tmp_path):
    """pull_dataset must not call ensure_subfolder (read-only)."""
    from ezpz.remotes.sync import pull_dataset
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    assert drive.ensured == []


def test_pull_records_none_gt_folder_id_when_missing(tmp_path):
    """pull records None gt_folder_id when Drive folder has no ground_truth/."""
    from ezpz.remotes.sync import load_sync_state, pull_dataset
    drive = FakeDrive(tree={"docs/inv-001.txt": b"doc only"})
    drive.subfolders = {"docs": "fld-docs"}   # no ground_truth
    pull_dataset(drive, tmp_path, "root1")
    state = load_sync_state(tmp_path / "invoices_v1")
    assert state["gt_folder_id"] is None


def test_push_creates_gt_folder_when_none(tmp_path):
    """push creates ground_truth/ on demand when gt_folder_id is None after a docs-only pull."""
    from ezpz.remotes.sync import pull_dataset, push_dataset
    drive = FakeDrive(tree={"docs/inv-001.txt": b"doc only"})
    drive.subfolders = {"docs": "fld-docs"}
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    (ddir / "ground_truth").mkdir(parents=True, exist_ok=True)
    (ddir / "ground_truth/inv-001.json").write_bytes(b'{"fields": {}}')
    s = push_dataset(drive, ddir)
    assert "ground_truth/inv-001.json" in s["pushed_new"]
    assert "ground_truth" in drive.ensured


# ---- F5: refresh token fallback ----

def test_refresh_error_falls_through_to_flow(monkeypatch, tmp_path):
    """Expired token whose refresh() raises falls through to re-consent flow."""
    import ezpz.remotes.gdrive as gdrive_mod
    creds_file = tmp_path / "client.json"
    creds_file.write_text("{}")
    monkeypatch.setenv("EZPZ_GDRIVE_CREDENTIALS", str(creds_file))
    monkeypatch.setattr(gdrive_mod, "_token_path", lambda: tmp_path / "tok.json")

    class FakeNewCreds:
        valid, expired, refresh_token = True, False, None
        def to_json(self): return '{"token": "new"}'

    class FakeExpiredCreds:
        valid, expired, refresh_token = False, True, "stale"
        def refresh(self, request): raise RuntimeError("Token revoked")

    flow_mod = types.ModuleType("google_auth_oauthlib.flow")
    class InstalledAppFlow:
        @classmethod
        def from_client_secrets_file(cls, p, s): return cls()
        def run_local_server(self, port=0): return FakeNewCreds()
    flow_mod.InstalledAppFlow = InstalledAppFlow

    oauth_pkg = types.ModuleType("google_auth_oauthlib")
    oauth_pkg.flow = flow_mod
    creds_mod = types.ModuleType("google.oauth2.credentials")
    class Credentials:
        @classmethod
        def from_authorized_user_file(cls, path, scopes): return FakeExpiredCreds()
    creds_mod.Credentials = Credentials

    transport_mod = types.ModuleType("google.auth.transport.requests")
    transport_mod.Request = object

    disc_mod = types.ModuleType("googleapiclient.discovery")
    disc_mod.build = lambda *a, **k: object()
    gapi_pkg = types.ModuleType("googleapiclient")
    gapi_pkg.discovery = disc_mod

    google_pkg = types.ModuleType("google")
    google_oauth2_pkg = types.ModuleType("google.oauth2")
    google_auth_pkg = types.ModuleType("google.auth")
    google_auth_transport_pkg = types.ModuleType("google.auth.transport")
    google_pkg.oauth2 = google_oauth2_pkg
    google_pkg.auth = google_auth_pkg
    google_auth_pkg.transport = google_auth_transport_pkg

    for name, m in {
        "google": google_pkg, "google.oauth2": google_oauth2_pkg,
        "google.auth": google_auth_pkg, "google.auth.transport": google_auth_transport_pkg,
        "google.auth.transport.requests": transport_mod,
        "google_auth_oauthlib": oauth_pkg, "google_auth_oauthlib.flow": flow_mod,
        "google.oauth2.credentials": creds_mod,
        "googleapiclient": gapi_pkg, "googleapiclient.discovery": disc_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, m)

    client = DriveClient.connect()
    assert isinstance(client, DriveClient)
    assert (tmp_path / "tok.json").read_text() == '{"token": "new"}'


# ---- F6: duplicate filenames ----

def test_pull_duplicate_reported_not_downloaded(tmp_path):
    """Duplicate relpath goes to 'duplicates', not downloaded, exit stays 0."""
    from ezpz.remotes.sync import pull_dataset
    drive = FakeDrive(
        tree={"docs/inv-001.txt": b"doc ok",
              "ground_truth/inv-001.json": b'{"fields": {}}'},
        duplicate_paths={"ground_truth/inv-001.json"},
    )
    s = pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    assert "ground_truth/inv-001.json" in s["duplicates"]
    assert not (ddir / "ground_truth/inv-001.json").exists()
    assert (ddir / "docs/inv-001.txt").exists()
    # manifest must NOT link to the duplicate GT
    from ezpz.remotes.sync import read_manifest
    recs = read_manifest(ddir)
    assert "ground_truth_path" not in recs.get("docs/inv-001.txt", {})


def test_pull_duplicate_keeps_old_pin(tmp_path):
    """Re-pull with a duplicate keeps the old pin."""
    from ezpz.remotes.sync import load_sync_state, pull_dataset
    drive = _fake()
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    old_pin = load_sync_state(ddir)["files"]["ground_truth/inv-001.json"]
    drive.duplicate_paths.add("ground_truth/inv-001.json")
    pull_dataset(drive, tmp_path, "root1")
    assert load_sync_state(ddir)["files"].get("ground_truth/inv-001.json") == old_pin


# ---- F7: unlinked GT warning ----

def test_push_unlinked_gt_warning(tmp_path):
    """New GT named after slug (not stem) flagged as unlinked; stem-named one is fine."""
    from ezpz.remotes.sync import pull_dataset, push_dataset
    drive = FakeDrive(tree={"docs/inv 002 FINAL.pdf": b"%PDF"})
    pull_dataset(drive, tmp_path, "root1")
    ddir = tmp_path / "invoices_v1"
    (ddir / "ground_truth").mkdir(parents=True, exist_ok=True)
    # named after slug — WRONG, should warn
    (ddir / "ground_truth/inv-002-final.json").write_bytes(b'{"fields": {}}')
    # named after exact stem — CORRECT, should not warn
    (ddir / "ground_truth/inv 002 FINAL.json").write_bytes(b'{"fields": {}}')
    s = push_dataset(drive, ddir)
    assert "ground_truth/inv-002-final.json" in s.get("unlinked_gt", [])
    assert "ground_truth/inv 002 FINAL.json" not in s.get("unlinked_gt", [])
