# Shared encrypted dataset store (`ezpz data`) — design

**Date:** 2026-07-02
**Status:** Approved (design review with Jonathan, 2026-07-02)

## Problem

Dataset documents (docs + ground truth + manifest) currently live only on each
developer's disk. The team needs a way to share datasets across teammates and
manage them (add, version, fetch), where the documents may be **very sensitive**
(real invoices, earnings transcripts — the ground-truth JSON contains the same
sensitive values as the docs).

Constraints:

- **Local-first must survive.** After a fetch, `ezpz run` works fully offline.
  No always-on daemon, no network mount.
- **No plaintext off-machine.** Neither GitHub nor the storage provider may
  ever see dataset content (bytes *or* filenames) unencrypted. This rules out
  Git LFS, plain DVC remotes, and server-side-encryption-only buckets.
- **Small trusted team** (~2–6 people), low ops appetite: no self-hosted
  services, minimal new tooling for teammates.
- Follow repo conventions: secrets by env-var **name**, no new Python
  dependencies added casually, core contracts untouched.

## Decision

A client-side-encrypted object-storage bucket, driven by **rclone crypt**,
wrapped in a new **`ezpz data`** CLI verb group. GitHub holds only code and
experiment YAMLs — no dataset content of any kind.

Rejected alternatives:

- **ZeroFS / NFS-mounted S3** — adds a daemon + mount dependency to every run;
  breaks local-first; young project as an availability dependency.
- **Git LFS in a private repo** — GitHub stores plaintext; LFS quotas; history
  bloat.
- **DVC + S3 remote** — good versioning fit, but no client-side encryption,
  and `manifest.jsonl` / `ground_truth/*.json` would sit readable in GitHub.
- **Per-recipient encryption (age-style)** — cleaner revocation semantics but
  meaningfully more key ceremony; disproportionate for a small trusted team.

## Architecture

Three pieces, no services:

1. **Bucket** — any S3-compatible store (AWS S3, Cloudflare R2, Backblaze B2).
   Provider choice is a setup-time detail; the design is identical across them.
   Provider sees only ciphertext with encrypted filenames.
2. **rclone crypt** — external binary (brew-installable), battle-tested NaCl
   secretbox (XSalsa20-Poly1305) encryption of file contents and names. ezpz
   shells out to it; **no new Python dependencies**.
3. **`ezpz data` CLI verbs** — teammates never touch rclone or its config:
   - `ezpz data list` — datasets/versions available in the remote.
   - `ezpz data push <name>@<version>` — upload a local dataset dir.
   - `ezpz data pull <name>@<version>` — materialize into
     `<root>/datasets/<name>/`, exactly where `resolve_dataset` already looks.

The synthetic `examples/datasets/` stay in git unchanged. Real datasets live
only in the encrypted remote and in a local, **gitignored** data root
(e.g. `data/datasets/`; exact path settled at implementation, with the
`.gitignore` entry added in the same change).

## Remote layout & versioning

Inside the crypt remote (everything below is encrypted at rest):

```
datasets/<name>@<version>/
    manifest.jsonl
    docs/…
    ground_truth/…
    checksums.json        # sha256 of every file in the version
index.json                # push log: {name, version, pusher, timestamp}
```

- **Versions are immutable.** `push` hard-refuses if `name@version` already
  exists remotely; fixing a doc means bumping the version. This keeps
  `name@version` references in experiment YAMLs trustworthy and extends the
  runs-are-reproducible invariant to data.
- `checksums.json` is computed at push time and verified file-by-file at pull
  time (same content-addressed philosophy as the blob store).
- `pull` stages into a temp directory, verifies all checksums, then atomically
  moves into `<root>/datasets/<name>/` — a failed pull leaves no local changes.
- `index.json` is appended on every successful push and is the "who changed
  what" record (complemented by bucket-provider access logs).

## Configuration & secrets

A `data:` section in a committed `ezpz.yaml` at the repo root (it contains no
secrets, so it is safe to check in). YAML — not TOML — keeps the file
consistent with the project's existing config format and avoids a `tomllib`
dependency below the 3.11 floor (the package targets Python >=3.10):

```yaml
data:
  endpoint: "https://<account>.r2.cloudflarestorage.com"   # plaintext, not secret
  bucket: "ezpz-datasets"                                   # plaintext, not secret
  region: "auto"
  access_key_env: "EZPZ_DATA_ACCESS_KEY"                    # env-var NAMES only
  secret_key_env: "EZPZ_DATA_SECRET_KEY"
  passphrase_env: "EZPZ_DATA_PASSPHRASE"
```

- Secrets follow the existing `api_key_env` convention: config names the env
  var; values come from the environment / `.env`; never inlined, never logged.
- ezpz generates the rclone configuration on the fly (env-var injection /
  ephemeral config), so no secret is written to disk.
- The passphrase lives in the team password manager. Each teammate gets their
  **own** bucket credential.

## Access & revocation model

Chosen model: **shared encryption passphrase + per-person bucket keys.**

- Onboard: give the person a bucket credential + password-manager access.
- Revoke: delete their bucket credential — they can fetch nothing new.
- If a revoked person may have copied both the passphrase and old ciphertext:
  rotate — pull all datasets, push under a new passphrase to a fresh
  bucket/prefix, delete the old. This is a **documented runbook, not tooling**
  (YAGNI at this team size).
- Known trade-off: ground-truth edits no longer get PR review (datasets are
  not in git). A change is "push a new version"; the index records who/when.
  Accepted as proportionate for a small trusted team.

## Errors & edge cases

- rclone not installed → clear error naming the install command.
- Push to an existing version → hard refuse with "bump the version" hint.
- Checksum mismatch on pull → error, no local mutation (temp-dir staging).
- Missing env var → error naming the variable, consistent with `api_key_env`
  handling elsewhere.
- Network down → affects only `ezpz data` verbs; `ezpz run` is untouched.
- Concurrent pushes → dataset prefixes can't conflict (immutability check),
  but `index.json` is read-modify-write and last-writer-wins; accepted at this
  team size, and `ezpz data list` falls back to listing prefixes directly so a
  lost index entry never hides a dataset.

## Testing

rclone supports a local-filesystem backend, so the full crypt round-trip runs
with zero network and zero cost (a local dir stands in for the bucket):

- push → pull round-trip fidelity (bytes + filenames survive encryption).
- immutability: second push to same `name@version` refuses.
- checksum-mismatch detection and no-partial-pull atomicity.
- missing-binary and missing-env-var error paths.
- Tests skip gracefully when rclone is absent; CI installs it.

## Scope

Touches `cli/` and `config/` only; no core contracts, adapters, scorers,
engine, or store changes. This is a standalone side-feature off the milestone
path (the main line is currently at M8).

Out of scope (deliberately): passphrase-rotation tooling, per-recipient
encryption, UI integration for dataset browsing, delta/partial-dataset sync,
non-S3 backends beyond what rclone already provides.
