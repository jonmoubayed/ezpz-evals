"""Google Drive transport: OAuth + a thin client. ALL Drive API calls live here.

The SDK (`.[gdrive]` extra) is imported lazily so this module always imports."""
from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

_FOLDER_URL = re.compile(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]+)")

SCOPES = ["https://www.googleapis.com/auth/drive"]
_FOLDER_MIME = "application/vnd.google-apps.folder"


def parse_folder_ref(ref: str) -> str:
    """Accept a raw folder id or a drive.google.com folder URL; return the folder id."""
    if "://" not in ref and "/" not in ref:
        return ref
    m = _FOLDER_URL.search(ref)
    if not m:
        raise ValueError(f"not a Drive folder id or folder URL: {ref}")
    return m.group(1)


def _token_path() -> Path:
    return Path(os.environ.get("EZPZ_HOME", str(Path.home() / ".ezpz"))) / "gdrive_token.json"


def _load_credentials(credentials_env: str) -> Any:
    """OAuth installed-app flow; token cached (0600) and refreshed. Lazy SDK imports."""
    secrets = os.environ.get(credentials_env)
    if not secrets:
        raise RuntimeError(
            f"{credentials_env} is not set. Create an OAuth client (Desktop app) in Google Cloud "
            f"Console, download the client-secrets JSON, and export {credentials_env}=/path/to/it."
        )
    try:
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as e:
        raise RuntimeError("Google Drive support needs the extra: pip install 'ezpz[gdrive]'") from e

    tok = _token_path()
    creds = None
    try:
        creds = Credentials.from_authorized_user_file(str(tok), SCOPES)
    except (FileNotFoundError, ValueError):
        pass
    if creds is not None and not creds.valid and creds.expired and creds.refresh_token:
        try:  # F5: refresh failure (revoked token) falls through to re-consent flow
            from google.auth.transport.requests import Request
            creds.refresh(Request())
        except Exception:
            creds = None
    if creds is None or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(secrets, SCOPES)
        creds = flow.run_local_server(port=0)
    tok.parent.mkdir(parents=True, exist_ok=True)
    tok.write_text(creds.to_json())
    tok.chmod(0o600)
    return creds


class DriveClient:
    """Every Drive API call lives here. `service` is injectable for tests."""

    def __init__(self, service: Any):
        self._svc = service

    @classmethod
    def connect(cls, credentials_env: str = "EZPZ_GDRIVE_CREDENTIALS") -> "DriveClient":
        creds = _load_credentials(credentials_env)
        try:
            from googleapiclient.discovery import build
        except ImportError as e:
            raise RuntimeError("Google Drive support needs the extra: pip install 'ezpz[gdrive]'") from e
        return cls(build("drive", "v3", credentials=creds))

    def resolve_folder(self, ref: str) -> dict:
        fid = parse_folder_ref(ref)
        meta = self._svc.files().get(fileId=fid, fields="id,name,mimeType",
                                     supportsAllDrives=True).execute()
        if meta.get("mimeType") != _FOLDER_MIME:
            raise ValueError(f"{ref} is not a folder")
        return {"id": meta["id"], "name": meta["name"]}

    def _children(self, folder_id: str) -> list[dict]:
        out, token = [], None
        while True:
            resp = self._svc.files().list(
                q=f"'{folder_id}' in parents and trashed=false",
                fields="nextPageToken,files(id,name,mimeType,md5Checksum,size)",
                pageToken=token, pageSize=1000,
                includeItemsFromAllDrives=True, supportsAllDrives=True,
            ).execute()
            out.extend(resp.get("files", []))
            token = resp.get("nextPageToken")
            if not token:
                return out

    def list_tree(self, folder_id: str) -> dict[str, dict]:
        """relpath -> {id, md5, size, mime}; recurses subfolders; md5 None for Google-native.
        Duplicate filenames (same relpath) are marked {duplicate: True} instead of silently
        clobbering — the caller must handle them."""
        tree: dict[str, dict] = {}
        stack: list[tuple[str, str]] = [(folder_id, "")]
        while stack:
            fid, prefix = stack.pop()
            for f in self._children(fid):
                rel = f"{prefix}{f['name']}"
                if f.get("mimeType") == _FOLDER_MIME:
                    stack.append((f["id"], f"{rel}/"))
                elif rel in tree:  # F6: second file with same name — mark as duplicate
                    tree[rel] = {"id": None, "md5": None, "size": 0, "mime": None, "duplicate": True}
                else:
                    tree[rel] = {"id": f["id"], "md5": f.get("md5Checksum"),
                                 "size": int(f.get("size", 0)), "mime": f.get("mimeType")}
        return tree

    def find_subfolder(self, folder_id: str, name: str) -> str | None:
        """Find a child folder by name; return its id or None (never creates). F4."""
        for f in self._children(folder_id):
            if f["name"] == name and f.get("mimeType") == _FOLDER_MIME:
                return f["id"]
        return None

    def download(self, file_id: str) -> bytes:
        from googleapiclient.http import MediaIoBaseDownload
        buf = io.BytesIO()
        dl = MediaIoBaseDownload(
            buf, self._svc.files().get_media(fileId=file_id, supportsAllDrives=True))
        done = False
        while not done:
            _, done = dl.next_chunk()
        return buf.getvalue()

    def _media(self, data: bytes, mime: str) -> Any:
        from googleapiclient.http import MediaIoBaseUpload
        return MediaIoBaseUpload(io.BytesIO(data), mimetype=mime, resumable=False)

    def upload_new(self, folder_id: str, name: str, data: bytes,
                   mime: str = "application/octet-stream") -> dict:
        meta = self._svc.files().create(
            body={"name": name, "parents": [folder_id]},
            media_body=self._media(data, mime), fields="id,md5Checksum",
            supportsAllDrives=True).execute()
        return {"id": meta["id"], "md5": meta.get("md5Checksum")}

    def update(self, file_id: str, data: bytes) -> dict:
        meta = self._svc.files().update(
            fileId=file_id, media_body=self._media(data, "application/octet-stream"),
            fields="id,md5Checksum", supportsAllDrives=True).execute()
        return {"id": meta["id"], "md5": meta.get("md5Checksum")}

    def file_md5(self, file_id: str) -> str | None:
        meta = self._svc.files().get(fileId=file_id, fields="md5Checksum",
                                     supportsAllDrives=True).execute()
        return meta.get("md5Checksum")

    def ensure_subfolder(self, folder_id: str, name: str) -> str:
        for f in self._children(folder_id):
            if f["name"] == name and f.get("mimeType") == _FOLDER_MIME:
                return f["id"]
        meta = self._svc.files().create(
            body={"name": name, "parents": [folder_id], "mimeType": _FOLDER_MIME},
            fields="id", supportsAllDrives=True).execute()
        return meta["id"]
