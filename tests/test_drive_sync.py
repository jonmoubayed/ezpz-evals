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
