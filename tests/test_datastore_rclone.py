"""rclone crypt round-trips through a LOCAL backend (no network). Skipped if rclone absent."""
import shutil

import pytest

from ezpz.datastore.rclone import (
    RcloneNotInstalled,
    find_rclone,
    local_backend,
    rclone_session,
)

pytestmark = pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")

PASS = "correct-horse-battery-staple"


def test_find_rclone_returns_path():
    assert "rclone" in find_rclone()


def test_find_rclone_raises_when_absent(monkeypatch):
    import ezpz.datastore.rclone as mod
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    with pytest.raises(RcloneNotInstalled):
        mod.find_rclone()


def test_sync_up_then_down_round_trips(tmp_path):
    bucket = tmp_path / "bucket"
    src = tmp_path / "src"
    (src / "docs").mkdir(parents=True)
    (src / "docs" / "a.txt").write_text("secret-payload")
    (src / "manifest.jsonl").write_text('{"slug":"a"}\n')

    with rclone_session(local_backend(str(bucket)), PASS) as rc:
        rc.sync_up(str(src), "datasets/ds@1")

    # Ciphertext on disk must NOT contain the plaintext (contents encrypted)...
    blobs = b"".join(p.read_bytes() for p in bucket.rglob("*") if p.is_file())
    assert b"secret-payload" not in blobs
    # ...and filenames must be encrypted (no "a.txt"/"manifest.jsonl" on disk).
    names = [p.name for p in bucket.rglob("*")]
    assert "a.txt" not in names and "manifest.jsonl" not in names

    dst = tmp_path / "dst"
    with rclone_session(local_backend(str(bucket)), PASS) as rc:
        rc.sync_down("datasets/ds@1", str(dst))
    assert (dst / "docs" / "a.txt").read_text() == "secret-payload"
    assert (dst / "manifest.jsonl").read_text() == '{"slug":"a"}\n'


def test_list_versions_and_exists(tmp_path):
    bucket = tmp_path / "bucket"
    src = tmp_path / "src"
    src.mkdir()
    (src / "f.txt").write_text("x")
    with rclone_session(local_backend(str(bucket)), PASS) as rc:
        assert rc.list_versions() == []                 # nothing yet
        assert rc.version_exists("datasets/ds@1") is False
        rc.sync_up(str(src), "datasets/ds@1")
        assert rc.list_versions() == ["ds@1"]
        assert rc.version_exists("datasets/ds@1") is True


def test_cat_missing_returns_none_and_rcat_round_trips(tmp_path):
    bucket = tmp_path / "bucket"
    with rclone_session(local_backend(str(bucket)), PASS) as rc:
        assert rc.cat("index.json") is None
        rc.rcat("index.json", b'{"runs": []}')
        assert rc.cat("index.json") == b'{"runs": []}'


def test_wrong_passphrase_cannot_read(tmp_path):
    bucket = tmp_path / "bucket"
    src = tmp_path / "src"
    src.mkdir()
    (src / "f.txt").write_text("classified")
    with rclone_session(local_backend(str(bucket)), PASS) as rc:
        rc.sync_up(str(src), "datasets/ds@1")
    dst = tmp_path / "dst"
    with rclone_session(local_backend(str(bucket)), "the-wrong-passphrase") as rc:
        with pytest.raises(Exception):
            rc.sync_down("datasets/ds@1", str(dst))
