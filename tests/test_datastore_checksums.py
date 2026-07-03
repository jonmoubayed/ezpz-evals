"""Checksums give a dataset dir a content-addressed fingerprint (verified on pull)."""
import hashlib

from ezpz.datastore.checksums import compute_checksums, verify_checksums


def _seed(root):
    (root / "docs").mkdir()
    (root / "docs" / "a.txt").write_text("alpha")
    (root / "manifest.jsonl").write_text('{"slug": "a"}\n')


def test_compute_is_sorted_and_excludes_checksums_file(tmp_path):
    _seed(tmp_path)
    (tmp_path / "checksums.json").write_text("{}")  # must be ignored
    sums = compute_checksums(str(tmp_path))
    assert list(sums.keys()) == ["docs/a.txt", "manifest.jsonl"]  # sorted, no checksums.json
    assert sums["docs/a.txt"] == hashlib.sha256(b"alpha").hexdigest()


def test_verify_passes_on_match(tmp_path):
    _seed(tmp_path)
    sums = compute_checksums(str(tmp_path))
    assert verify_checksums(str(tmp_path), sums) == []


def test_verify_flags_modified_missing_and_extra(tmp_path):
    _seed(tmp_path)
    sums = compute_checksums(str(tmp_path))
    (tmp_path / "docs" / "a.txt").write_text("ALPHA-changed")   # modified
    (tmp_path / "manifest.jsonl").unlink()                       # missing
    (tmp_path / "extra.txt").write_text("x")                     # extra
    bad = verify_checksums(str(tmp_path), sums)
    assert bad == ["docs/a.txt", "extra.txt", "manifest.jsonl"]
