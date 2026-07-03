"""push/pull/list orchestration over a LOCAL rclone backend. Skipped if rclone absent."""
import shutil

import pytest

from ezpz.datastore.rclone import local_backend
from ezpz.datastore.store import (
    ChecksumMismatch,
    DatasetExists,
    DatasetRef,
    list_datasets,
    pull,
    push,
)

pytestmark = pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")

PASS = "team-shared-passphrase"


def _make_dataset(root, name="invoices_v1", body="inv-001 total 42"):
    ds = root / "datasets" / name
    (ds / "docs").mkdir(parents=True)
    (ds / "docs" / "inv-001.txt").write_text(body)
    (ds / "ground_truth").mkdir()
    (ds / "ground_truth" / "inv-001.json").write_text('{"total": 42}')
    (ds / "manifest.jsonl").write_text('{"slug":"inv-001","path":"docs/inv-001.txt"}\n')
    return ds


def test_datasetref_parse_and_prefix():
    ref = DatasetRef.parse("invoices_v1@2")
    assert (ref.name, ref.version, ref.prefix) == ("invoices_v1", "2", "datasets/invoices_v1@2")
    with pytest.raises(ValueError):
        DatasetRef.parse("no-version")


def test_push_then_pull_into_clean_root_round_trips(tmp_path):
    bucket = local_backend(str(tmp_path / "bucket"))
    src_root = tmp_path / "alice"
    _make_dataset(src_root)
    push(str(src_root), "invoices_v1@1", bucket, PASS, pusher="alice")

    dst_root = tmp_path / "bob"        # bob has nothing locally
    pull(str(dst_root), "invoices_v1@1", bucket, PASS)
    assert (dst_root / "datasets" / "invoices_v1" / "docs" / "inv-001.txt").read_text() == "inv-001 total 42"
    assert (dst_root / "datasets" / "invoices_v1" / "ground_truth" / "inv-001.json").read_text() == '{"total": 42}'
    # the internal checksums file is not left in the materialized dataset
    assert not (dst_root / "datasets" / "invoices_v1" / "checksums.json").exists()


def test_push_is_immutable(tmp_path):
    bucket = local_backend(str(tmp_path / "bucket"))
    root = tmp_path / "alice"
    _make_dataset(root)
    push(str(root), "invoices_v1@1", bucket, PASS, pusher="alice")
    with pytest.raises(DatasetExists):
        push(str(root), "invoices_v1@1", bucket, PASS, pusher="alice")   # same version refused


def test_list_datasets_reports_pushed_versions(tmp_path):
    bucket = local_backend(str(tmp_path / "bucket"))
    root = tmp_path / "alice"
    _make_dataset(root, name="invoices_v1")
    push(str(root), "invoices_v1@1", bucket, PASS, pusher="alice")
    _make_dataset(root, name="earnings_v1", body="northwind q1")
    push(str(root), "earnings_v1@1", bucket, PASS, pusher="alice")
    listed = list_datasets(bucket, PASS)
    pairs = sorted((d["name"], d["version"]) for d in listed)
    assert pairs == [("earnings_v1", "1"), ("invoices_v1", "1")]


def test_pull_detects_tampering_and_leaves_worktree_untouched(tmp_path, monkeypatch):
    bucket_path = tmp_path / "bucket"
    bucket = local_backend(str(bucket_path))
    root = tmp_path / "alice"
    _make_dataset(root)
    push(str(root), "invoices_v1@1", bucket, PASS, pusher="alice")

    # Corrupt one ciphertext object in the bucket so decrypted bytes won't match checksums.
    import os
    files = [p for p in bucket_path.rglob("*") if p.is_file()]
    victim = max(files, key=lambda p: p.stat().st_size)      # the doc, not tiny metadata
    with open(victim, "r+b") as fh:
        fh.seek(0)
        fh.write(os.urandom(16))

    dst_root = tmp_path / "bob"
    (dst_root / "datasets").mkdir(parents=True)
    with pytest.raises((ChecksumMismatch, Exception)):
        pull(str(dst_root), "invoices_v1@1", bucket, PASS)
    # bob's worktree got no partial dataset
    assert not (dst_root / "datasets" / "invoices_v1").exists()
