"""Content-addressed fingerprint of a dataset directory: {relpath: sha256}. Written at push,
verified file-by-file at pull. Same philosophy as the blob store — the hash is the identity."""
from __future__ import annotations

import hashlib
from pathlib import Path

CHECKSUMS_FILE = "checksums.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_checksums(dir_path: str) -> dict[str, str]:
    """sha256 of every file under ``dir_path`` (recursive), keyed by sorted POSIX relpath.
    A top-level checksums.json is excluded so it never checksums itself."""
    root = Path(dir_path)
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel == CHECKSUMS_FILE:
            continue
        out[rel] = _sha256(path)
    return dict(sorted(out.items()))


def verify_checksums(dir_path: str, expected: dict[str, str]) -> list[str]:
    """Return sorted relpaths that are missing, altered, or unexpectedly extra. [] == exact match."""
    actual = compute_checksums(dir_path)
    bad: set[str] = set()
    for rel, digest in expected.items():
        if actual.get(rel) != digest:
            bad.add(rel)          # missing or modified
    for rel in actual:
        if rel not in expected:
            bad.add(rel)          # extra file on disk
    return sorted(bad)
