"""Orchestration for `ezpz data`: immutable, checksummed, atomically-pulled datasets.
Backend-agnostic — takes a Backend + passphrase so it unit-tests over a local rclone remote."""
from __future__ import annotations

import getpass
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ezpz.datastore.checksums import compute_checksums, verify_checksums
from ezpz.datastore.rclone import Backend, rclone_session

CHECKSUMS_NAME = "checksums.json"
INDEX_NAME = "index.json"


@dataclass
class DatasetRef:
    name: str
    version: str

    @property
    def prefix(self) -> str:
        return f"datasets/{self.name}@{self.version}"

    @classmethod
    def parse(cls, ref: str) -> "DatasetRef":
        name, sep, version = ref.partition("@")
        if not sep or not name or not version:
            raise ValueError(f"dataset ref must be 'name@version', got {ref!r}")
        return cls(name=name, version=version)


class DatasetExists(RuntimeError):
    pass


class ChecksumMismatch(RuntimeError):
    def __init__(self, bad: list[str]):
        super().__init__(f"checksum verification failed for: {', '.join(bad)}")
        self.bad = bad


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def push(
    root: str,
    ref: str,
    backend: Backend,
    passphrase: str,
    *,
    pusher: Optional[str] = None,
) -> None:
    dref = DatasetRef.parse(ref)
    local_dir = Path(root) / "datasets" / dref.name
    if not local_dir.is_dir():
        raise FileNotFoundError(f"no local dataset at {local_dir}")

    with rclone_session(backend, passphrase) as rc:
        if rc.version_exists(dref.prefix):
            raise DatasetExists(f"{ref} already exists remotely — bump the version to change it")

        staging = Path(tempfile.mkdtemp(prefix="ezpz-push-"))
        try:
            dest = staging / "ds"
            shutil.copytree(local_dir, dest)
            sums = compute_checksums(str(dest))
            (dest / CHECKSUMS_NAME).write_text(json.dumps(sums, indent=2, sort_keys=True))
            rc.sync_up(str(dest), dref.prefix)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        raw = rc.cat(INDEX_NAME)
        index = json.loads(raw.decode()) if raw else {"datasets": []}
        index.setdefault("datasets", []).append(
            {
                "name": dref.name,
                "version": dref.version,
                "pusher": pusher or getpass.getuser(),
                "pushed_at": _now_iso(),
            }
        )
        rc.rcat(INDEX_NAME, json.dumps(index, indent=2).encode())


def pull(root: str, ref: str, backend: Backend, passphrase: str) -> None:
    dref = DatasetRef.parse(ref)
    target = Path(root) / "datasets" / dref.name

    with rclone_session(backend, passphrase) as rc:
        staging: Optional[Path] = Path(tempfile.mkdtemp(prefix="ezpz-pull-"))
        try:
            rc.sync_down(dref.prefix, str(staging))
            sums_path = staging / CHECKSUMS_NAME
            if not sums_path.exists():
                raise ChecksumMismatch([CHECKSUMS_NAME + " missing"])
            expected = json.loads(sums_path.read_text())
            sums_path.unlink()                                   # exclude before verify + materialize
            bad = verify_checksums(str(staging), expected)
            if bad:
                raise ChecksumMismatch(bad)

            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(staging), str(target))               # atomic-ish replace
            staging = None                                       # moved; don't rmtree
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)


def list_datasets(backend: Backend, passphrase: str) -> list[dict]:
    with rclone_session(backend, passphrase) as rc:
        raw = rc.cat(INDEX_NAME)
        if raw:
            try:
                return json.loads(raw.decode()).get("datasets", [])
            except json.JSONDecodeError:
                pass
        out = []
        for name_at_ver in rc.list_versions():
            name, _, version = name_at_ver.partition("@")
            out.append({"name": name, "version": version})
        return out
