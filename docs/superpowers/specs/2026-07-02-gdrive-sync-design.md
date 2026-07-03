# Google Drive Sync — Design

**Date:** 2026-07-02 · **Status:** approved (interactive brainstorm)
**Feature:** `ezpz drive` — pull datasets/ground truth from Google Drive, push GT corrections and
run exports back. Drive is a **sync remote**, never a runtime dependency.

## Problem

Teams keep source documents and ground-truth labels in shared Drive folders. Today they must
hand-download files into `datasets/<name>/` and hand-author `manifest.jsonl`; after a hill-climb
session corrects GT locally, the Drive copies go stale. ezpz needs first-class pull/push so the
Drive folder and the local dataset stay honestly in sync — without compromising the local-first,
offline-reproducible run model.

## Decisions (made with the user)

1. **Drive holds:** source documents (datasets), ground-truth files, and run exports. NOT the
   blob store or cache — those stay local (invariant 5).
2. **Auth:** Google OAuth installed-app flow (browser consent on first use, token cached).
   Service accounts out of scope; credential loader kept small so one can drop in later.
3. **Sync model:** explicit `ezpz drive pull` / `push` / `status` commands producing a normal
   local dataset. Runs read local files exactly as today; executor/adapters/store untouched.
4. **GT round-trip:** push-back **with per-file drift check** — pull records each file's Drive id
   + checksum; push refuses any file whose Drive copy changed since the pull.
5. **Shape:** one Drive module + CLI sub-app + per-dataset sync record. No generic "remotes"
   abstraction until a second remote actually materializes (YAGNI).

## Drive layout convention

A dataset folder in Drive mirrors the local dataset layout:

```
<Drive folder>/
  docs/            # source documents, any file type
  ground_truth/    # <doc-stem>.json per labeled doc — {"fields": {...}}, "__ABSENT__", key-omitted
```

- A doc in `docs/` with no matching `ground_truth/<stem>.json` is **unlabeled** (three GT states
  preserved end-to-end).
- Anything else in the folder is ignored and listed in the pull summary.

## Components

### `src/ezpz/remotes/gdrive.py` — auth + DriveClient

- New optional extra **`.[gdrive]`**: `google-api-python-client` + `google-auth-oauthlib`.
  Imports are lazy (inside methods), same pattern as adapter SDKs — the module imports fine
  without the extra installed.
- OAuth installed-app flow. Client-secrets file path from **`EZPZ_GDRIVE_CREDENTIALS`**
  (env-var-name convention; error message explains setup when unset). Cached token at
  `~/.ezpz/gdrive_token.json`, written mode 0600, auto-refreshed. No secret material ever logged.
- **Scope: full `https://www.googleapis.com/auth/drive`** — required because we pull arbitrary
  shared folders AND update existing files (`drive.file` only sees app-created files). Called out
  in docs.
- `DriveClient` wraps every API call: `resolve_folder(id_or_url)`, `list_tree(folder_id)`
  (recursive; returns relpath → {id, md5Checksum, size, mimeType}), `download(file_id, dest)`,
  `upload_new(folder_id, name, bytes)`, `update(file_id, bytes)`, `ensure_subfolder(folder_id,
  name)`. Constructor accepts an injectable service/transport for tests (the `_generate`-stub
  seam pattern). Google Docs-native files (no md5) are ignored+reported in v1, not exported.

### Sync record — `datasets/<name>/.drive.json`

```json
{"folder_id": "...", "folder_name": "...", "pulled_at": "ISO-8601",
 "files": {"docs/inv1.pdf": {"id": "...", "md5": "...", "size": 12345},
           "ground_truth/inv1.json": {"id": "...", "md5": "...", "size": 200}}}
```

Written on pull, read by push/status. Contains no secrets; users may commit it (team-shared
pinning) or gitignore it — their call, documented.

### CLI — `ezpz drive` sub-app (Typer command group in `cli/main.py`)

- **`ezpz drive pull <folder-id|url> --dataset NAME [--force] [--prune]`**
  1. Resolve folder; list `docs/` + `ground_truth/` trees.
  2. Download new/changed files into `datasets/NAME/…`. A file whose LOCAL content differs from
     its pulled md5 (user- or hill-climb-modified) is **skipped unless `--force`** and listed.
  3. Generate/merge `manifest.jsonl`: doc_id = slugified doc stem, `source` = relative doc path,
     `ground_truth_path` = matching GT relpath when present. **Re-pull preserves existing
     entries' doc_id/tags** (merge keyed by source path). Files gone from Drive are reported;
     deleted locally only with `--prune`.
  4. Write `.drive.json`; print summary (new / updated / unchanged / skipped-local-modified /
     ignored) and remind the user to bump the dataset version in experiment refs when contents
     changed (runs pin `manifest_hash`, so drift is already visible downstream).
- **`ezpz drive push [--dataset NAME] [--run RUN_ID] [--to FOLDER_ID]`**
  - *GT push-back:* for each local GT file whose content md5 ≠ pulled md5 → fetch current Drive
    md5: unchanged since pull → upload new revision, update `.drive.json`; changed → **refuse
    that file** ("remote changed since your pull — re-pull first"), continue with the rest.
    New local GT files (labeled after pull) upload as new files in `ground_truth/`.
  - *Export:* `--run` uploads `store.export(run_id)` JSON as `ezpz-export-<run_id>.json` to
    `--to` or an `ezpz-exports/` subfolder of the dataset's folder.
  - Source documents are **pull-only** in v1 (docs never pushed).
- **`ezpz drive status [--dataset NAME]`** — three-way table (local vs pulled vs remote):
  locally-modified / remote-changed / both (conflict) / in-sync / untracked. No writes.
- **`--dataset` defaults:** on `pull`, omitted `--dataset` derives the name from the Drive
  folder's name (slugified); on `push`/`status`, it defaults to the only dataset that has a
  `.drive.json` — if zero or several qualify, the command errors and lists the candidates.

### Hill-climb interaction — zero coupling

`climb/fixes.py` keeps editing local GT files and knows nothing about Drive. Corrected files
simply show as *locally modified* in `drive status`, and `drive push` round-trips them under the
drift check. Undo restores bytes → file returns to in-sync (md5 matches again).

## What does not change

Executor, adapters, scorers, store, cache, normalization, UI server, climb: **untouched**. Runs
remain fully local and offline-reproducible. The CLI gains one sub-app; `pyproject.toml` gains
one optional extra; README + CLAUDE.md commands line get a mention.

## Error handling

- Missing extra → "pip install 'ezpz[gdrive]'" message. Missing credentials env/file → setup
  instructions. Expired/revoked token → re-consent flow. Network/HTTP errors → clear per-file
  messages; pull/push continue with remaining files and exit non-zero if anything failed.
- Push never partially-overwrites a refused file; pull never overwrites local modifications
  without `--force`. All expected failures are printed rows, not tracebacks.

## Testing (no network, ever)

`tests/test_drive_sync.py` with an in-memory stub DriveClient (dict folder tree + md5s):
- pull: layout + manifest generation, unlabeled docs, ignored files reported
- re-pull: doc_id/tags preserved, local-modified skipped without `--force`, `--prune` semantics
- push: only-changed GT uploaded; per-file drift refusal (remote md5 moved); new-GT upload;
  export upload lands in the right folder
- status: all five states classified correctly
- auth: token cache round-trip with a stubbed flow; no-extra import error message
- CLI wiring via Typer CliRunner. DoD per milestone: `pytest` + `ruff check`.

## Out of scope (v1)

Pushing source documents up; background/continuous sync; `drive://` runtime URIs; service
accounts; Google Docs-native export; labeling spreadsheets; generic remotes abstraction.
