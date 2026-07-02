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
