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
