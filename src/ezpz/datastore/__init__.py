"""Share encrypted datasets across teammates: rclone-crypt over an S3-compatible
bucket, wrapped by `ezpz data list/push/pull`. Datasets never leave a machine in
plaintext (contents AND filenames are encrypted client-side before upload)."""
from __future__ import annotations
