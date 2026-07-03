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
