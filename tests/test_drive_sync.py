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
