"""Share encrypted datasets across teammates: rclone-crypt over an S3-compatible
bucket, wrapped by `ezpz data list/push/pull`. Datasets never leave a machine in
plaintext (contents AND filenames are encrypted client-side before upload)."""
from __future__ import annotations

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
