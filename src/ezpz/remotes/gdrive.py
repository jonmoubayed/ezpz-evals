"""Google Drive transport: OAuth + a thin client. ALL Drive API calls live here.

The SDK (`.[gdrive]` extra) is imported lazily so this module always imports."""
from __future__ import annotations

import re

_FOLDER_URL = re.compile(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]+)")


def parse_folder_ref(ref: str) -> str:
    """Accept a raw folder id or a drive.google.com folder URL; return the folder id."""
    if "://" not in ref and "/" not in ref:
        return ref
    m = _FOLDER_URL.search(ref)
    if not m:
        raise ValueError(f"not a Drive folder id or folder URL: {ref}")
    return m.group(1)
