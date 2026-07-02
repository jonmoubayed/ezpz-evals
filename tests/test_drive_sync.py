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
    assert slugify("Invoice 001 (Final)") == "invoice-001-final"
    assert slugify("already-good_name.2") == "already-good_name.2"
