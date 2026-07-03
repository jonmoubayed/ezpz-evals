"""Pure Drive<->dataset sync logic. Talks to a client object (duck-typed) — no SDK here."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SYNC_FILE = ".drive.json"

_SYNC_DIRS = ("docs/", "ground_truth/")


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


def read_manifest(dataset_dir: Path) -> dict[str, dict]:
    """manifest.jsonl -> {path: record}. Missing file -> {}."""
    mf = dataset_dir / "manifest.jsonl"
    if not mf.exists():
        return {}
    recs: dict[str, dict] = {}
    for line in mf.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            recs[rec["path"]] = rec
    return recs


def write_manifest(dataset_dir: Path, recs: dict[str, dict]) -> None:
    lines = [json.dumps(recs[p]) for p in sorted(recs)]
    (dataset_dir / "manifest.jsonl").write_text("\n".join(lines) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pull_dataset(
    client: Any,
    datasets_root: Path,
    folder_ref: str,
    dataset_name: str | None = None,
    force: bool = False,
    prune: bool = False,
) -> dict:
    """Materialize a Drive folder (docs/ + ground_truth/) into datasets/<name>/.

    Never overwrites a locally-modified file without force; deletions only with prune
    (and only when the local copy is unmodified vs its pulled md5)."""
    folder = client.resolve_folder(folder_ref)
    name = dataset_name or slugify(folder["name"])
    ddir = datasets_root / name
    old_state = load_sync_state(ddir) or {"files": {}}
    remote = client.list_tree(folder["id"])

    summary: dict[str, Any] = {
        "dataset": name, "new": [], "updated": [], "unchanged": [],
        "skipped_local_modified": [], "ignored": [], "gone_remote": [], "pruned": [],
    }
    files_state: dict[str, dict] = {}

    # --- Phase 1: process files present in remote ---
    for rel in sorted(remote):
        meta = remote[rel]
        if not rel.startswith(_SYNC_DIRS) or meta["md5"] is None:
            summary["ignored"].append(rel)
            continue
        local = ddir / rel
        pulled = old_state["files"].get(rel)
        if local.exists():
            lmd5 = local_md5(local)
            if lmd5 == meta["md5"]:
                summary["unchanged"].append(rel)
            elif pulled and lmd5 != pulled["md5"] and not force:
                summary["skipped_local_modified"].append(rel)
                files_state[rel] = pulled  # keep the old pin; push handles divergence
                continue
            else:
                local.write_bytes(client.download(meta["id"]))
                summary["updated"].append(rel)
        else:
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(client.download(meta["id"]))
            summary["new"].append(rel)
        files_state[rel] = {"id": meta["id"], "md5": meta["md5"], "size": meta["size"]}

    # --- Phase 2: handle files gone from remote (pinned but absent from remote) ---
    remote_paths = set(remote)
    pinned = {rel for rel in old_state["files"] if rel.startswith(_SYNC_DIRS)}
    gone = sorted(pinned - remote_paths)

    recs = read_manifest(ddir)

    for rel in gone:
        local = ddir / rel
        pulled = old_state["files"].get(rel)
        unmodified = local.exists() and bool(pulled) and local_md5(local) == pulled["md5"]
        if prune and unmodified:
            local.unlink()
            summary["pruned"].append(rel)
            if rel.startswith("docs/"):
                recs.pop(rel, None)
            else:
                # GT file pruned: drop ground_truth_path from the owning doc's manifest record
                for doc_rec in recs.values():
                    if doc_rec.get("ground_truth_path") == rel:
                        doc_rec.pop("ground_truth_path", None)
                        break
            # pin is intentionally dropped (not added to files_state)
        else:
            summary["gone_remote"].append(rel)
            if pulled:
                files_state[rel] = pulled  # retain pin so later pulls can still track it

    # --- Phase 3: update manifest records for docs present in remote ---
    for rel in sorted(files_state):
        if not rel.startswith("docs/"):
            continue
        if rel not in remote:
            continue  # gone-remote doc — manifest record untouched
        rec = recs.get(rel) or {"slug": slugify(Path(rel).stem), "path": rel}
        gt_rel = f"ground_truth/{Path(rel).stem}.json"
        if gt_rel in remote:
            rec["ground_truth_path"] = gt_rel
        recs[rel] = rec

    write_manifest(ddir, recs)

    save_sync_state(ddir, {
        "folder_id": folder["id"],
        "folder_name": folder["name"],
        "pulled_at": _now(),
        "docs_folder_id": client.ensure_subfolder(folder["id"], "docs"),
        "gt_folder_id": client.ensure_subfolder(folder["id"], "ground_truth"),
        "files": files_state,
    })
    return summary
