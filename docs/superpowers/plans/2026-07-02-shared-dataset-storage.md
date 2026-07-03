# Shared Encrypted Dataset Store (`ezpz data`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let teammates share and manage sensitive eval datasets through a client-side-encrypted S3-compatible bucket, driven by three CLI verbs (`ezpz data list/push/pull`), with datasets never appearing in plaintext off-machine.

**Architecture:** A new isolated `src/ezpz/datastore/` package holds four focused modules — config loading, an rclone subprocess wrapper, checksum compute/verify, and push/pull/list orchestration. `rclone crypt` (external binary, no Python dependency) encrypts file contents and names before upload. The CLI adds a `data` sub-app that is a thin wrapper over the orchestration layer. Nothing in `core/`, `adapters/`, `scorers/`, `engine/`, or `store/` changes.

**Tech Stack:** Python 3.10+, Pydantic v2 (already used), PyYAML (already used), Typer + Rich (already used), `rclone` external binary, stdlib `subprocess`/`hashlib`/`tempfile`/`shutil`/`getpass`.

## Global Constraints

- **Python floor `>=3.10`.** No `tomllib`, no `match`-only-3.10 features assumed beyond 3.10. Config is YAML, parsed with the already-present `yaml` module.
- **No new Python dependencies.** rclone is an external binary located via `shutil.which`; all crypto/sync is delegated to it.
- **Secrets by env-var NAME only.** Config stores the *names* of env vars (`access_key_env`, `secret_key_env`, `passphrase_env`); values are read from `os.environ` (populated from `.env` by the existing `load_dotenv`). Never inline, never log, never write a secret to a persisted file.
- **No plaintext off-machine.** rclone crypt uses `filename_encryption = standard` and `directory_name_encryption = true`. The ephemeral rclone config file (which contains the obscured passphrase) lives only in a `0700` temp dir, `0600` file, and is deleted in a `finally`.
- **Immutable versions.** `push` refuses if `datasets/<name>@<version>` already exists remotely. Fixing data means bumping the version.
- **Atomic pull.** `pull` stages into a temp dir, verifies every checksum, and only then replaces `<root>/datasets/<name>/`. A failed pull leaves the working tree untouched.
- **Isolated package note.** The spec's scope line said "cli/ and config/ only"; this plan adds one new isolated package `src/ezpz/datastore/` plus CLI wiring and a `.gitignore` line. It touches no existing core contracts, adapters, scorers, engine, or store code — honoring the spec's intent (leave the load-bearing core undisturbed).
- **House style:** `from __future__ import annotations` at the top of every new module; type-annotate public functions; tests are `tests/test_*.py` pytest functions using `tmp_path`/`monkeypatch`; keep module docstrings terse and purpose-first like the existing ones.
- **Verification per task:** after each task run `pytest <the task's test file>` (green) and `ruff check src/ezpz/datastore tests/test_datastore*.py` (clean) before committing.

---

## File Structure

- `src/ezpz/datastore/__init__.py` — package docstring; re-exports the public orchestration functions and error types.
- `src/ezpz/datastore/config.py` — `DataConfig` Pydantic model + `load_data_config(root)` (reads `<root>/ezpz.yaml` `data:` section) + `resolve_secrets(cfg, env)` → `ResolvedSecrets`. Owns the "what/where/which-env-vars" knowledge and the `MissingEnvVar` error.
- `src/ezpz/datastore/checksums.py` — `compute_checksums(dir)` and `verify_checksums(dir, expected)`. Pure filesystem + hashing, no rclone.
- `src/ezpz/datastore/rclone.py` — `find_rclone()`, `obscure()`, `Backend` (s3 or local), `rclone_session(...)` context manager yielding an `Rclone` object with `list_versions/version_exists/sync_up/sync_down/cat/rcat`. All subprocess + ephemeral-config knowledge lives here (the churn-prone layer).
- `src/ezpz/datastore/store.py` — `DatasetRef`, `push()`, `pull()`, `list_datasets()`. Orchestrates config + checksums + rclone; owns immutability, staging/atomic-move, and `index.json` append. Defines `DatasetExists`, `ChecksumMismatch`.
- `src/ezpz/cli/main.py` — MODIFY: add a `data` Typer sub-app with `list/push/pull` commands (thin wrappers translating exceptions to Rich output + exit codes).
- `.gitignore` — MODIFY: add `/datasets/` (root-anchored; does not affect committed `examples/datasets/`).
- Tests: `tests/test_datastore_config.py`, `tests/test_datastore_checksums.py`, `tests/test_datastore_rclone.py`, `tests/test_datastore_store.py`, `tests/test_cli_data.py`.

---

## Task 1: `DataConfig` — load the `data:` section and resolve secrets

**Files:**
- Create: `src/ezpz/datastore/__init__.py`
- Create: `src/ezpz/datastore/config.py`
- Test: `tests/test_datastore_config.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces:
  - `class DataConfig(BaseModel)` fields: `endpoint: str`, `bucket: str`, `region: str = "auto"`, `access_key_env: str = "EZPZ_DATA_ACCESS_KEY"`, `secret_key_env: str = "EZPZ_DATA_SECRET_KEY"`, `passphrase_env: str = "EZPZ_DATA_PASSPHRASE"`.
  - `load_data_config(root: str) -> DataConfig | None` — parses `<root>/ezpz.yaml`; returns `None` if the file is missing or has no `data:` key.
  - `class ResolvedSecrets` (dataclass) fields: `access_key: str`, `secret_key: str`, `passphrase: str`.
  - `class MissingEnvVar(RuntimeError)` with attribute `.var: str`.
  - `resolve_secrets(cfg: DataConfig, env: Mapping[str, str] | None = None) -> ResolvedSecrets` — reads from `env` (default `os.environ`); raises `MissingEnvVar` naming the first unset/empty var.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_datastore_config.py
"""DataConfig reads the `data:` section of ezpz.yaml; secrets resolve by env-var NAME."""
import pytest

from ezpz.datastore.config import (
    DataConfig,
    MissingEnvVar,
    load_data_config,
    resolve_secrets,
)


def _write_yaml(root, body: str):
    (root / "ezpz.yaml").write_text(body)


def test_load_returns_none_when_no_file(tmp_path):
    assert load_data_config(str(tmp_path)) is None


def test_load_returns_none_when_no_data_section(tmp_path):
    _write_yaml(tmp_path, "other:\n  x: 1\n")
    assert load_data_config(str(tmp_path)) is None


def test_load_parses_data_section_with_defaults(tmp_path):
    _write_yaml(
        tmp_path,
        "data:\n"
        '  endpoint: "https://acct.r2.cloudflarestorage.com"\n'
        '  bucket: "ezpz-datasets"\n',
    )
    cfg = load_data_config(str(tmp_path))
    assert cfg is not None
    assert cfg.endpoint == "https://acct.r2.cloudflarestorage.com"
    assert cfg.bucket == "ezpz-datasets"
    assert cfg.region == "auto"                       # default applied
    assert cfg.passphrase_env == "EZPZ_DATA_PASSPHRASE"  # default env-var name


def test_resolve_secrets_reads_named_env_vars(tmp_path):
    cfg = DataConfig(endpoint="e", bucket="b")
    env = {
        "EZPZ_DATA_ACCESS_KEY": "AK",
        "EZPZ_DATA_SECRET_KEY": "SK",
        "EZPZ_DATA_PASSPHRASE": "hunter2",
    }
    secrets = resolve_secrets(cfg, env)
    assert (secrets.access_key, secrets.secret_key, secrets.passphrase) == ("AK", "SK", "hunter2")


def test_resolve_secrets_raises_named_error_when_missing(tmp_path):
    cfg = DataConfig(endpoint="e", bucket="b")
    with pytest.raises(MissingEnvVar) as exc:
        resolve_secrets(cfg, {"EZPZ_DATA_ACCESS_KEY": "AK"})  # secret + passphrase missing
    assert exc.value.var == "EZPZ_DATA_SECRET_KEY"            # names the first missing var
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_datastore_config.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'ezpz.datastore'`.

- [ ] **Step 3: Write the package init**

```python
# src/ezpz/datastore/__init__.py
"""Share encrypted datasets across teammates: rclone-crypt over an S3-compatible
bucket, wrapped by `ezpz data list/push/pull`. Datasets never leave a machine in
plaintext (contents AND filenames are encrypted client-side before upload)."""
from __future__ import annotations
```

- [ ] **Step 4: Write the implementation**

```python
# src/ezpz/datastore/config.py
"""`data:` config (endpoint/bucket + env-var NAMES for secrets) and secret resolution.
The config file is committed and secret-free; values come from the environment/.env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import yaml
from pydantic import BaseModel


class DataConfig(BaseModel):
    endpoint: str
    bucket: str
    region: str = "auto"
    access_key_env: str = "EZPZ_DATA_ACCESS_KEY"
    secret_key_env: str = "EZPZ_DATA_SECRET_KEY"
    passphrase_env: str = "EZPZ_DATA_PASSPHRASE"


def load_data_config(root: str) -> Optional[DataConfig]:
    """Read the `data:` section of ``<root>/ezpz.yaml``. None if the file or section is absent."""
    path = Path(root) / "ezpz.yaml"
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text()) or {}
    section = data.get("data")
    if not section:
        return None
    return DataConfig.model_validate(section)


@dataclass
class ResolvedSecrets:
    access_key: str
    secret_key: str
    passphrase: str


class MissingEnvVar(RuntimeError):
    """A configured env-var name is unset or empty."""

    def __init__(self, var: str):
        super().__init__(f"environment variable {var!r} is not set (referenced from ezpz.yaml data:)")
        self.var = var


def resolve_secrets(cfg: DataConfig, env: Optional[Mapping[str, str]] = None) -> ResolvedSecrets:
    """Resolve the three configured env-var names to values. Raises MissingEnvVar on the first gap."""
    src: Mapping[str, str] = os.environ if env is None else env

    def _need(var: str) -> str:
        val = src.get(var)
        if not val:
            raise MissingEnvVar(var)
        return val

    return ResolvedSecrets(
        access_key=_need(cfg.access_key_env),
        secret_key=_need(cfg.secret_key_env),
        passphrase=_need(cfg.passphrase_env),
    )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_datastore_config.py -q`
Expected: PASS (5 passed).

- [ ] **Step 6: Lint and commit**

```bash
ruff check src/ezpz/datastore/config.py src/ezpz/datastore/__init__.py tests/test_datastore_config.py
git add src/ezpz/datastore/__init__.py src/ezpz/datastore/config.py tests/test_datastore_config.py
git commit -m "feat(datastore): DataConfig loader + secret resolution by env-var name"
```

---

## Task 2: Checksums — content-addressed manifest of a dataset dir

**Files:**
- Create: `src/ezpz/datastore/checksums.py`
- Test: `tests/test_datastore_checksums.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `compute_checksums(dir_path: str) -> dict[str, str]` — maps each file's POSIX relative path (sorted) to its sha256 hex. Recurses; **excludes** a top-level `checksums.json` if present.
  - `verify_checksums(dir_path: str, expected: dict[str, str]) -> list[str]` — returns a sorted list of relative paths that are missing or whose hash differs (also flags extra files present on disk but not in `expected`). Empty list means the directory matches exactly.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_datastore_checksums.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_datastore_checksums.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'ezpz.datastore.checksums'`.

- [ ] **Step 3: Write the implementation**

```python
# src/ezpz/datastore/checksums.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_datastore_checksums.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Lint and commit**

```bash
ruff check src/ezpz/datastore/checksums.py tests/test_datastore_checksums.py
git add src/ezpz/datastore/checksums.py tests/test_datastore_checksums.py
git commit -m "feat(datastore): compute/verify dataset checksums"
```

---

## Task 3: rclone wrapper — ephemeral crypt config + subprocess verbs

**Files:**
- Create: `src/ezpz/datastore/rclone.py`
- Test: `tests/test_datastore_rclone.py`

**Interfaces:**
- Consumes: `DataConfig`, `ResolvedSecrets` from Task 1.
- Produces:
  - `class RcloneError(RuntimeError)`, `class RcloneNotInstalled(RcloneError)`.
  - `find_rclone() -> str` — path to the binary via `shutil.which`; raises `RcloneNotInstalled` with an install hint.
  - `obscure(rclone_bin: str, secret: str) -> str` — returns rclone's obscured form of a passphrase (runs `rclone obscure -` with the secret on stdin).
  - `@dataclass class Backend` — `kind: str` (`"s3"` or `"local"`), plus fields used by the config builder. Helpers `s3_backend(cfg, secrets) -> Backend` and `local_backend(path: str) -> Backend`.
  - `rclone_session(backend: Backend, passphrase: str, rclone_bin: str | None = None) -> ContextManager[Rclone]` — writes a `0600` temp config (0700 dir) defining an underlying remote + a `secret:` crypt remote over it, yields an `Rclone`, deletes the temp dir on exit.
  - `class Rclone` methods (all operate against the `secret:` crypt remote):
    - `list_versions() -> list[str]` — dir names under `datasets/` (e.g. `["invoices_v1@1", ...]`); `[]` if `datasets/` doesn't exist yet.
    - `version_exists(prefix: str) -> bool` — `prefix` like `datasets/invoices_v1@2`.
    - `sync_up(local_dir: str, prefix: str) -> None` — `rclone copy <local_dir> secret:<prefix>`.
    - `sync_down(prefix: str, local_dir: str) -> None` — `rclone copy secret:<prefix> <local_dir>`.
    - `cat(remote_path: str) -> bytes | None` — file bytes, or `None` if absent.
    - `rcat(remote_path: str, data: bytes) -> None` — write bytes to a remote file (stdin).

**Note on testability:** every test here uses `local_backend(tmp_path/"bucket")` so rclone encrypts into a local directory — no network, no cloud account. All tests are guarded by a module-level skip when `rclone` is not on PATH.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_datastore_rclone.py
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
    assert find_rclone().endswith("rclone") or "rclone" in find_rclone()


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
```

Add a non-skipped test for the missing-binary path (does not require rclone):

```python
def test_find_rclone_raises_when_absent(monkeypatch):
    import ezpz.datastore.rclone as mod
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    with pytest.raises(RcloneNotInstalled):
        mod.find_rclone()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_datastore_rclone.py -q`
Expected: FAIL — `test_find_rclone_raises_when_absent` errors with `ModuleNotFoundError`/`AttributeError` (module not yet written); the rclone-guarded tests skip if rclone is absent.

- [ ] **Step 3: Write the implementation**

```python
# src/ezpz/datastore/rclone.py
"""Thin wrapper over the `rclone` binary. Builds an EPHEMERAL crypt config (0600, deleted on
exit) so the obscured passphrase never persists, and exposes the handful of verbs the store
needs. This is the churn-prone layer — all rclone flags live here and nowhere else."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

_INSTALL_HINT = "install rclone: `brew install rclone` (macOS) or https://rclone.org/install/"


class RcloneError(RuntimeError):
    pass


class RcloneNotInstalled(RcloneError):
    def __init__(self) -> None:
        super().__init__(f"rclone not found on PATH — {_INSTALL_HINT}")


def find_rclone() -> str:
    path = shutil.which("rclone")
    if not path:
        raise RcloneNotInstalled()
    return path


def obscure(rclone_bin: str, secret: str) -> str:
    """rclone stores crypt passwords 'obscured'; produce that form from the plaintext passphrase."""
    proc = subprocess.run(
        [rclone_bin, "obscure", "-"],
        input=secret.encode(),
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RcloneError(f"rclone obscure failed: {proc.stderr.decode(errors='replace')}")
    return proc.stdout.decode().strip()


@dataclass
class Backend:
    kind: str                       # "s3" | "local"
    # s3 fields (unused for local):
    endpoint: str = ""
    bucket: str = ""
    region: str = "auto"
    access_key: str = ""
    secret_key: str = ""
    # local field (unused for s3):
    path: str = ""

    def base_remote(self) -> str:
        """The crypt remote's underlying target, i.e. where ciphertext lands."""
        if self.kind == "local":
            return self.path.rstrip("/")
        return f"base:{self.bucket}"


def s3_backend(cfg, secrets) -> Backend:  # cfg: DataConfig, secrets: ResolvedSecrets
    return Backend(
        kind="s3",
        endpoint=cfg.endpoint,
        bucket=cfg.bucket,
        region=cfg.region,
        access_key=secrets.access_key,
        secret_key=secrets.secret_key,
    )


def local_backend(path: str) -> Backend:
    Path(path).mkdir(parents=True, exist_ok=True)
    return Backend(kind="local", path=path)


def _config_body(backend: Backend, obscured_pass: str) -> str:
    """rclone config text: an underlying remote (s3 or local) + a `secret:` crypt over it."""
    if backend.kind == "s3":
        base = (
            "[base]\n"
            "type = s3\n"
            "provider = Other\n"
            "env_auth = false\n"
            f"access_key_id = {backend.access_key}\n"
            f"secret_access_key = {backend.secret_key}\n"
            f"endpoint = {backend.endpoint}\n"
            f"region = {backend.region}\n"
        )
    else:
        base = "[base]\ntype = local\n"
    crypt = (
        "[secret]\n"
        "type = crypt\n"
        f"remote = {backend.base_remote()}\n"
        "filename_encryption = standard\n"
        "directory_name_encryption = true\n"
        f"password = {obscured_pass}\n"
    )
    return base + crypt


@contextmanager
def rclone_session(
    backend: Backend, passphrase: str, rclone_bin: Optional[str] = None
) -> Iterator["Rclone"]:
    rclone_bin = rclone_bin or find_rclone()
    obscured = obscure(rclone_bin, passphrase)
    tmpdir = tempfile.mkdtemp(prefix="ezpz-rclone-")
    try:
        cfg_path = Path(tmpdir) / "rclone.conf"
        cfg_path.write_text(_config_body(backend, obscured))
        cfg_path.chmod(0o600)
        yield Rclone(rclone_bin, str(cfg_path))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


class Rclone:
    """Verbs against the `secret:` crypt remote. Paths are crypt-relative (e.g. 'datasets/ds@1')."""

    def __init__(self, rclone_bin: str, config_path: str):
        self._bin = rclone_bin
        self._cfg = config_path

    def _run(self, *args: str, input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            [self._bin, "--config", self._cfg, *args],
            input=input_bytes,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RcloneError(
                f"rclone {' '.join(args)} failed (exit {proc.returncode}): "
                f"{proc.stderr.decode(errors='replace').strip()}"
            )
        return proc

    def list_versions(self) -> list[str]:
        # `lsf --dirs-only` over datasets/; tolerate the dir not existing yet.
        try:
            proc = self._run("lsf", "--dirs-only", "secret:datasets")
        except RcloneError:
            return []
        return sorted(line.rstrip("/") for line in proc.stdout.decode().splitlines() if line.strip())

    def version_exists(self, prefix: str) -> bool:
        name = prefix.split("/", 1)[1] if "/" in prefix else prefix
        return name in self.list_versions()

    def sync_up(self, local_dir: str, prefix: str) -> None:
        self._run("copy", local_dir, f"secret:{prefix}")

    def sync_down(self, prefix: str, local_dir: str) -> None:
        self._run("copy", f"secret:{prefix}", local_dir)

    def cat(self, remote_path: str) -> Optional[bytes]:
        try:
            proc = self._run("cat", f"secret:{remote_path}")
        except RcloneError:
            return None
        return proc.stdout

    def rcat(self, remote_path: str, data: bytes) -> None:
        self._run("rcat", f"secret:{remote_path}", input_bytes=data)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_datastore_rclone.py -q`
Expected: PASS if rclone is installed (round-trip, filename encryption, list/exists, cat/rcat, wrong-passphrase all green); otherwise the rclone-guarded tests SKIP and `test_find_rclone_raises_when_absent` PASSES. Install locally with `brew install rclone` to exercise the full suite.

- [ ] **Step 5: Lint and commit**

```bash
ruff check src/ezpz/datastore/rclone.py tests/test_datastore_rclone.py
git add src/ezpz/datastore/rclone.py tests/test_datastore_rclone.py
git commit -m "feat(datastore): rclone crypt wrapper with ephemeral config"
```

---

## Task 4: Store orchestration — push/pull/list with immutability + atomic pull

**Files:**
- Create: `src/ezpz/datastore/store.py`
- Modify: `src/ezpz/datastore/__init__.py` (re-export public API)
- Test: `tests/test_datastore_store.py`

**Interfaces:**
- Consumes: `Backend`/`rclone_session` (Task 3), `compute_checksums`/`verify_checksums` (Task 2), `DataConfig`/`ResolvedSecrets`/`s3_backend` (Tasks 1/3).
- Produces:
  - `@dataclass class DatasetRef` — `name: str`, `version: str`; `@property prefix -> str` returns `f"datasets/{name}@{version}"`; `classmethod parse(ref: str) -> DatasetRef` splits `name@version` (raises `ValueError` if no `@`).
  - `class DatasetExists(RuntimeError)`, `class ChecksumMismatch(RuntimeError)` (attr `.bad: list[str]`).
  - `push(root, ref, backend, passphrase, *, pusher=None) -> None`
  - `pull(root, ref, backend, passphrase) -> None`
  - `list_datasets(backend, passphrase) -> list[dict]`
  - `CHECKSUMS_NAME = "checksums.json"`, `INDEX_NAME = "index.json"`.

  A `backend` + `passphrase` are passed in (not a `DataConfig`) so the store is backend-agnostic and unit-testable with `local_backend`. The CLI (Task 5) builds the s3 backend from config.

**Behavior contract:**
- `push`: (1) refuse via `DatasetExists` if `ref.prefix` already exists remotely; (2) copy the local `<root>/datasets/<name>` into a temp staging dir; (3) write `checksums.json` into staging; (4) `sync_up` staging → `ref.prefix`; (5) read `index.json` (or start `{"datasets": []}`), append `{name, version, pusher, pushed_at}`, `rcat` it back. `pusher` defaults to `getpass.getuser()`; `pushed_at` is `datetime.now(timezone.utc).isoformat()`.
- `pull`: (1) `sync_down` `ref.prefix` → temp dir; (2) load `checksums.json`, `verify_checksums` on the temp dir **minus** the checksums file; on mismatch raise `ChecksumMismatch` (working tree untouched); (3) remove `checksums.json` from the temp dir, then atomically replace `<root>/datasets/<name>` (remove existing dir, `shutil.move` temp into place).
- `list_datasets`: return the parsed `index.json` `"datasets"` list if present; else synthesize from `list_versions()` (each `"n@v"` → `{"name": n, "version": v}`), so a lost index entry never hides a dataset.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_datastore_store.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_datastore_store.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'ezpz.datastore.store'` (or SKIP if rclone absent — install it to actually drive this task).

- [ ] **Step 3: Write the implementation**

```python
# src/ezpz/datastore/store.py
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
        staging = Path(tempfile.mkdtemp(prefix="ezpz-pull-"))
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
```

- [ ] **Step 4: Re-export the public API**

```python
# src/ezpz/datastore/__init__.py  (append below the existing docstring/imports)
from ezpz.datastore.config import (
    DataConfig,
    MissingEnvVar,
    ResolvedSecrets,
    load_data_config,
    resolve_secrets,
)
from ezpz.datastore.rclone import (
    RcloneError,
    RcloneNotInstalled,
    local_backend,
    s3_backend,
)
from ezpz.datastore.store import (
    ChecksumMismatch,
    DatasetExists,
    DatasetRef,
    list_datasets,
    pull,
    push,
)

__all__ = [
    "DataConfig", "MissingEnvVar", "ResolvedSecrets", "load_data_config", "resolve_secrets",
    "RcloneError", "RcloneNotInstalled", "local_backend", "s3_backend",
    "ChecksumMismatch", "DatasetExists", "DatasetRef", "list_datasets", "pull", "push",
]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_datastore_store.py -q`
Expected: PASS with rclone installed (round-trip, immutability, list, tamper-detection); SKIP otherwise. Then run the whole datastore suite: `pytest tests/test_datastore_*.py -q`.

- [ ] **Step 6: Lint and commit**

```bash
ruff check src/ezpz/datastore tests/test_datastore_store.py
git add src/ezpz/datastore/store.py src/ezpz/datastore/__init__.py tests/test_datastore_store.py
git commit -m "feat(datastore): push/pull/list with immutability + atomic verified pull"
```

---

## Task 5: CLI — `ezpz data list/push/pull` + gitignore

**Files:**
- Modify: `src/ezpz/cli/main.py` (add the `data` sub-app near the other `@app.command()` defs)
- Modify: `.gitignore` (add `/datasets/`)
- Test: `tests/test_cli_data.py`

**Interfaces:**
- Consumes: everything re-exported from `ezpz.datastore` (Task 4) plus `s3_backend` (Task 3) and `load_data_config`/`resolve_secrets` (Task 1).
- Produces: three Typer commands under a `data` sub-app. Each resolves config from `Path.cwd()`, and translates the datastore exceptions into Rich messages + non-zero `typer.Exit` codes. Factor the shared setup into one helper `_data_ctx()` returning `(backend, passphrase, root)` or exiting with a clear message.

**CLI behavior:**
- Missing `ezpz.yaml`/`data:` → `rprint("[red]no data: config found[/red] — add a data: section to ezpz.yaml")`, exit 1.
- `MissingEnvVar` → `rprint(f"[red]missing secret:[/red] set ${e.var}")`, exit 1.
- `RcloneNotInstalled` → print the install hint, exit 1.
- `data push <ref>`: on `DatasetExists` → exit 1 with the "bump the version" message; on success → `rprint(f"[green]pushed[/green] {ref}")`.
- `data pull <ref>`: on `ChecksumMismatch` → `rprint("[red]integrity check failed[/red] ...")`, exit 1; on success → `rprint(f"[green]pulled[/green] {ref} → datasets/<name>/")`.
- `data list`: print a Rich table of name/version (and pusher/pushed_at when present); empty → `rprint("[dim]no datasets in the remote yet[/dim]")`.

**Testability:** the CLI helper reads config + secrets from cwd/env, then delegates to the datastore functions. Tests use Typer's `CliRunner`, a `tmp_path` cwd with an `ezpz.yaml` whose `data:` points at a **local** backend, and monkeypatch env vars. To let the CLI target a local backend in tests without special-casing production code, `_data_ctx()` builds the backend from config via `s3_backend`; the local-backend path is exercised by monkeypatching `ezpz.cli.main._backend_from_config` to return `local_backend(...)`. (Define `_backend_from_config(cfg, secrets)` as a one-line wrapper around `s3_backend` precisely so tests can patch it.)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli_data.py
"""`ezpz data` CLI: config discovery, error translation, and a push→list→pull round trip."""
import shutil

import pytest
from typer.testing import CliRunner

from ezpz.cli.main import app

runner = CliRunner()

RCLONE = shutil.which("rclone") is not None


def _project(tmp_path, name="invoices_v1"):
    (tmp_path / "ezpz.yaml").write_text(
        "data:\n"
        '  endpoint: "http://unused.local"\n'
        '  bucket: "unused"\n'
    )
    ds = tmp_path / "datasets" / name
    (ds / "docs").mkdir(parents=True)
    (ds / "docs" / "inv-001.txt").write_text("inv-001 total 42")
    (ds / "manifest.jsonl").write_text('{"slug":"inv-001","path":"docs/inv-001.txt"}\n')
    return tmp_path


def _set_env(monkeypatch):
    monkeypatch.setenv("EZPZ_DATA_ACCESS_KEY", "AK")
    monkeypatch.setenv("EZPZ_DATA_SECRET_KEY", "SK")
    monkeypatch.setenv("EZPZ_DATA_PASSPHRASE", "team-pass")


def test_no_config_errors_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["data", "list"])
    assert result.exit_code == 1
    assert "no data: config" in result.output


def test_missing_env_var_names_it(tmp_path, monkeypatch):
    _project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EZPZ_DATA_ACCESS_KEY", raising=False)
    result = runner.invoke(app, ["data", "list"])
    assert result.exit_code == 1
    assert "EZPZ_DATA_ACCESS_KEY" in result.output


@pytest.mark.skipif(not RCLONE, reason="rclone not installed")
def test_push_list_pull_round_trip(tmp_path, monkeypatch):
    from ezpz.datastore.rclone import local_backend
    import ezpz.cli.main as cli

    bucket = str(tmp_path / "bucket")
    monkeypatch.setattr(cli, "_backend_from_config", lambda cfg, secrets: local_backend(bucket))

    alice = _project(tmp_path / "alice")
    _set_env(monkeypatch)
    monkeypatch.chdir(alice)
    r1 = runner.invoke(app, ["data", "push", "invoices_v1@1"])
    assert r1.exit_code == 0, r1.output
    assert "pushed" in r1.output

    r2 = runner.invoke(app, ["data", "list"])
    assert r2.exit_code == 0
    assert "invoices_v1" in r2.output and "1" in r2.output

    # second push of same version is refused
    r3 = runner.invoke(app, ["data", "push", "invoices_v1@1"])
    assert r3.exit_code == 1
    assert "bump the version" in r3.output

    # bob pulls into an empty project (same bucket, same passphrase)
    bob = tmp_path / "bob"
    (bob / "datasets").mkdir(parents=True)
    (bob / "ezpz.yaml").write_text('data:\n  endpoint: "http://unused.local"\n  bucket: "unused"\n')
    monkeypatch.chdir(bob)
    r4 = runner.invoke(app, ["data", "pull", "invoices_v1@1"])
    assert r4.exit_code == 0, r4.output
    assert (bob / "datasets" / "invoices_v1" / "docs" / "inv-001.txt").read_text() == "inv-001 total 42"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli_data.py -q`
Expected: FAIL — `data` is not a known command (`test_no_config_errors_cleanly` gets a non-1 exit / usage error), confirming the sub-app isn't wired yet.

- [ ] **Step 3: Implement the CLI sub-app**

Add near the top of `src/ezpz/cli/main.py` (with the other imports):

```python
from ezpz.datastore import (
    ChecksumMismatch,
    DatasetExists,
    RcloneNotInstalled,
    list_datasets,
    load_data_config,
    pull as datastore_pull,
    push as datastore_push,
    resolve_secrets,
    s3_backend,
)
```

Add this block after `app` is created (and after `_now`/helpers, anywhere among the command defs):

```python
data_app = typer.Typer(add_completion=False, help="share encrypted datasets across teammates")
app.add_typer(data_app, name="data")


def _backend_from_config(cfg, secrets):
    """Build the rclone backend from config. Patched in tests to target a local backend."""
    return s3_backend(cfg, secrets)


def _data_ctx():
    """Resolve (backend, passphrase, root) from cwd, or print + exit on any misconfiguration."""
    root = str(Path.cwd())
    cfg = load_data_config(root)
    if cfg is None:
        rprint("[red]no data: config found[/red] — add a data: section to ezpz.yaml")
        raise typer.Exit(1)
    try:
        secrets = resolve_secrets(cfg)
    except Exception as e:  # MissingEnvVar
        var = getattr(e, "var", None)
        rprint(f"[red]missing secret:[/red] set ${var}" if var else f"[red]{e}[/red]")
        raise typer.Exit(1)
    try:
        backend = _backend_from_config(cfg, secrets)
    except RcloneNotInstalled as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    return backend, secrets.passphrase, root


@data_app.command("list")
def data_list():
    backend, passphrase, _root = _data_ctx()
    try:
        rows = list_datasets(backend, passphrase)
    except RcloneNotInstalled as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    if not rows:
        rprint("[dim]no datasets in the remote yet[/dim]")
        return
    table = Table("name", "version", "pusher", "pushed_at")
    for r in rows:
        table.add_row(r.get("name", ""), r.get("version", ""), r.get("pusher", ""), r.get("pushed_at", ""))
    rprint(table)


@data_app.command("push")
def data_push(ref: str = typer.Argument(..., help="dataset ref, e.g. invoices_v1@2")):
    backend, passphrase, root = _data_ctx()
    try:
        datastore_push(root, ref, backend, passphrase)
    except DatasetExists as e:
        rprint(f"[red]refusing to push:[/red] {e}")
        raise typer.Exit(1)
    except (RcloneNotInstalled, FileNotFoundError, ValueError) as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    rprint(f"[green]pushed[/green] {ref}")


@data_app.command("pull")
def data_pull(ref: str = typer.Argument(..., help="dataset ref, e.g. invoices_v1@2")):
    backend, passphrase, root = _data_ctx()
    try:
        datastore_pull(root, ref, backend, passphrase)
    except ChecksumMismatch as e:
        rprint(f"[red]integrity check failed[/red] — {e}. Nothing was written.")
        raise typer.Exit(1)
    except (RcloneNotInstalled, ValueError) as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    name = ref.split("@", 1)[0]
    rprint(f"[green]pulled[/green] {ref} → datasets/{name}/")
```

- [ ] **Step 4: Add the gitignore entry**

Append to `.gitignore` under the ezpz-local-state section:

```gitignore
# Pulled datasets (real, possibly sensitive) — synced via `ezpz data`, never committed.
# examples/datasets/ stays tracked; this root-anchored rule only ignores ./datasets/.
/datasets/
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_cli_data.py -q`
Expected: PASS — `test_no_config_errors_cleanly` and `test_missing_env_var_names_it` always run and pass; the round-trip test passes with rclone installed (else skips).

- [ ] **Step 6: Full suite + lint**

Run: `pytest -q` (whole suite green; datastore tests skip if rclone absent) and `ruff check src/ezpz tests`.
Expected: PASS / clean.

- [ ] **Step 7: Commit**

```bash
git add src/ezpz/cli/main.py .gitignore tests/test_cli_data.py
git commit -m "feat(cli): ezpz data list/push/pull + gitignore real datasets"
```

---

## Task 6: Docs — README/CLAUDE pointer + example `ezpz.yaml`

**Files:**
- Create: `examples/ezpz.yaml` (a committed, secret-free template)
- Modify: `CLAUDE.md` (one line under the repo map / commands pointing at `ezpz data`)

**Interfaces:** none (documentation only).

- [ ] **Step 1: Write the example config template**

```yaml
# examples/ezpz.yaml — copy to your project root as ezpz.yaml and edit.
# This file is committed and MUST stay secret-free: it names env vars, never values.
# Datasets are client-side encrypted (rclone crypt) before upload; the bucket provider
# and GitHub never see plaintext contents OR filenames. Requires the `rclone` binary
# (`brew install rclone`). Manage datasets with: ezpz data list | push name@ver | pull name@ver
data:
  endpoint: "https://<account>.r2.cloudflarestorage.com"   # any S3-compatible endpoint
  bucket: "ezpz-datasets"
  region: "auto"
  access_key_env: "EZPZ_DATA_ACCESS_KEY"                    # each teammate: own bucket key
  secret_key_env: "EZPZ_DATA_SECRET_KEY"
  passphrase_env: "EZPZ_DATA_PASSPHRASE"                    # shared, in the team password manager
```

- [ ] **Step 2: Add the CLAUDE.md pointer**

Under the `## Commands` section of `CLAUDE.md`, add:

```markdown
- Share datasets (encrypted): `ezpz data push <name>@<ver>` · `ezpz data pull <name>@<ver>` · `ezpz data list`
  — needs the `rclone` binary and an `ezpz.yaml` `data:` section (see `examples/ezpz.yaml`).
```

- [ ] **Step 3: Verify docs render / no broken references**

Run: `pytest -q` (unchanged, still green) and confirm `examples/ezpz.yaml` parses:
`python -c "import yaml; yaml.safe_load(open('examples/ezpz.yaml'))"`
Expected: no error.

- [ ] **Step 4: Commit**

```bash
git add examples/ezpz.yaml CLAUDE.md
git commit -m "docs: ezpz data usage + example ezpz.yaml template"
```

---

## Self-Review (completed during planning)

- **Spec coverage:** architecture → Tasks 1–5; remote layout + immutable versions → Task 4; checksums → Tasks 2/4; config + secrets by env-var name → Tasks 1/5 + Task 6 template; access/revocation → docs (runbook, no code, per spec YAGNI); errors & edge cases (rclone missing, existing version, checksum mismatch, missing env var, network isolation) → Tasks 3/4/5; testing via local backend → Tasks 3/4/5; `index.json` concurrent-write fallback → `list_datasets` synthesizes from `list_versions()` (Task 4). All spec sections map to a task.
- **Placeholder scan:** no TBD/TODO; every code step shows complete code; every test shows real assertions.
- **Type consistency:** `Backend`, `DatasetRef.prefix` (`datasets/<name>@<version>`), `rclone_session`, `s3_backend`/`local_backend`, `resolve_secrets`, `push/pull/list_datasets(root, ref, backend, passphrase)` signatures are used identically across Tasks 3→4→5. `_backend_from_config` is defined in Task 5 and is the single monkeypatch seam used by the CLI test.
- **Known trade-off carried from spec:** ground-truth edits bypass PR review (datasets aren't in git); `index.json` records who/when; `list_datasets` degrades gracefully if the index is lost.
```
