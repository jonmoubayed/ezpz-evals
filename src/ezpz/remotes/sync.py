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
    dataset_dir.mkdir(parents=True, exist_ok=True)  # F2: ensure dir exists even on empty pull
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
        "failed": [], "duplicates": [],  # F1, F6
    }
    files_state: dict[str, dict] = {}

    # --- Phase 1: process files present in remote ---
    for rel in sorted(remote):
        meta = remote[rel]
        # F6: duplicate filename in this Drive folder — report but do not download
        if meta.get("duplicate"):
            summary["duplicates"].append(rel)
            if rel in old_state["files"]:
                files_state[rel] = old_state["files"][rel]  # retain old pin
            continue
        if not rel.startswith(_SYNC_DIRS) or meta["md5"] is None:
            summary["ignored"].append(rel)
            continue
        local = ddir / rel
        pulled = old_state["files"].get(rel)
        try:  # F1: per-file error containment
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
        except Exception as e:
            summary["failed"].append((rel, str(e)))
            if pulled:  # retain old pin so next pull can still track it
                files_state[rel] = pulled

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
        if gt_rel in files_state:  # F8: link only if actually downloaded (not duplicate, not failed)
            rec["ground_truth_path"] = gt_rel
        recs[rel] = rec

    write_manifest(ddir, recs)

    save_sync_state(ddir, {
        "folder_id": folder["id"],
        "folder_name": folder["name"],
        "pulled_at": _now(),
        "docs_folder_id": client.find_subfolder(folder["id"], "docs"),      # F4: read-only
        "gt_folder_id": client.find_subfolder(folder["id"], "ground_truth"), # F4: read-only
        "files": files_state,
    })
    return summary


def push_dataset(client: Any, dataset_dir: Path,
                 export: tuple[str, bytes] | None = None,
                 to_folder: str | None = None) -> dict:
    """Upload locally-modified GT (per-file drift check) and optionally a run export.

    A file whose Drive copy changed since our pull is REFUSED (re-pull first) — never
    clobber a teammate's re-label. Source docs are pull-only by design."""
    state = load_sync_state(dataset_dir)
    if state is None:
        raise ValueError(f"{dataset_dir} has no {SYNC_FILE} — run `ezpz drive pull` first")

    summary: dict[str, Any] = {"pushed": [], "pushed_new": [], "refused_drift": [],
                               "in_sync": [], "export_uploaded": None,
                               "failed": [], "unlinked_gt": []}  # F1, F7
    gt_dir = dataset_dir / "ground_truth"
    for local in sorted(gt_dir.rglob("*.json") if gt_dir.exists() else []):
        rel = local.relative_to(dataset_dir).as_posix()  # F8: posix paths on all platforms
        pinned = state["files"].get(rel)
        data = local.read_bytes()
        # F1: one try/except wraps the WHOLE per-file body — the drift-check GET
        # (file_md5) and every upload/update branch — so a transient error on any of
        # them routes to summary["failed"] and leaves that file's old pin intact,
        # instead of aborting the loop and stranding pins set for earlier files.
        try:
            if pinned is None:
                if state.get("gt_folder_id") is None:  # F4: create folder on demand (push-only)
                    state["gt_folder_id"] = client.ensure_subfolder(
                        state["folder_id"], "ground_truth")
                meta = client.upload_new(state["gt_folder_id"], local.name, data,
                                         mime="application/json")
                state["files"][rel] = {"id": meta["id"], "md5": meta["md5"], "size": len(data)}
                summary["pushed_new"].append(rel)
            elif hashlib.md5(data).hexdigest() == pinned["md5"]:
                summary["in_sync"].append(rel)
            elif client.file_md5(pinned["id"]) != pinned["md5"]:
                summary["refused_drift"].append(rel)   # remote moved since our pull
            else:
                meta = client.update(pinned["id"], data)
                state["files"][rel] = {"id": pinned["id"], "md5": meta["md5"], "size": len(data)}
                summary["pushed"].append(rel)
        except Exception as e:
            summary["failed"].append((rel, str(e)))

    # F7: detect new GT files whose stem matches no doc stem (naming trap)
    doc_stems = {Path(r).stem for r in state["files"] if r.startswith("docs/")}
    for gt_rel in summary["pushed_new"]:
        if Path(gt_rel).stem not in doc_stems:
            summary["unlinked_gt"].append(gt_rel)

    if export is not None:
        export_name, export_bytes = export
        folder_id = to_folder or client.ensure_subfolder(state["folder_id"], "ezpz-exports")
        client.upload_new(folder_id, export_name, export_bytes, mime="application/json")
        summary["export_uploaded"] = export_name

    save_sync_state(dataset_dir, state)
    return summary


def dataset_status(client: Any, dataset_dir: Path) -> dict[str, str]:
    """Three-way classification; read-only. States: in_sync | local_modified |
    remote_changed | conflict | untracked_local | remote_new."""
    state = load_sync_state(dataset_dir)
    if state is None:
        raise ValueError(f"{dataset_dir} has no {SYNC_FILE} — run `ezpz drive pull` first")
    remote = client.list_tree(state["folder_id"])

    out: dict[str, str] = {}
    local_files = {p.relative_to(dataset_dir).as_posix()  # F8: posix paths on all platforms
                   for d in ("docs", "ground_truth") if (dataset_dir / d).exists()
                   for p in (dataset_dir / d).rglob("*") if p.is_file()}
    for rel in sorted(local_files | {r for r in remote if r.startswith(_SYNC_DIRS)}):
        pinned = state["files"].get(rel)
        local = dataset_dir / rel
        rmeta = remote.get(rel)
        if pinned is None:
            out[rel] = "untracked_local" if local.exists() else "remote_new"
            continue
        local_moved = local.exists() and local_md5(local) != pinned["md5"]
        remote_moved = rmeta is not None and rmeta["md5"] != pinned["md5"]
        if local_moved and remote_moved:
            out[rel] = "conflict"
        elif local_moved:
            out[rel] = "local_modified"
        elif remote_moved or rmeta is None:
            out[rel] = "remote_changed"
        else:
            out[rel] = "in_sync"
    return out
