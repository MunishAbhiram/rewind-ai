"""Project storage on disk. No database: each project is a folder with a meta.json.

uploads/<id>/source.<ext>   the uploaded file, byte-for-byte unchanged
uploads/<id>/original.png   decoded, orientation-corrected copy used for processing
uploads/<id>/thumb.jpg      thumbnail for the dashboard
uploads/<id>/manual_mask.png  optional user-painted damage mask
uploads/<id>/meta.json      status, options, step progress, image info
outputs/<id>/result.png, mask.png, result_thumb.jpg
"""
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import config

_lock = threading.RLock()
ID_RE = re.compile(r"^[0-9a-f]{32}$")


def new_id() -> str:
    return uuid.uuid4().hex


def valid_id(pid: str) -> bool:
    return bool(ID_RE.match(pid or ""))


def upload_dir(pid: str) -> Path:
    return config.UPLOADS_DIR / pid


def output_dir(pid: str) -> Path:
    return config.OUTPUTS_DIR / pid


def init_dirs():
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def save_meta(pid: str, meta: dict):
    meta["updated_at"] = time.time()
    path = upload_dir(pid) / "meta.json"
    tmp = path.with_suffix(".json.tmp")
    with _lock:
        tmp.write_text(json.dumps(meta, indent=2))
        os.replace(tmp, path)                       # atomic: readers never see half a file


def load_meta(pid: str):
    if not valid_id(pid):
        return None
    path = upload_dir(pid) / "meta.json"
    with _lock:
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None


def update_meta(pid: str, **fields) -> dict:
    with _lock:
        meta = load_meta(pid) or {}
        meta.update(fields)
        save_meta(pid, meta)
        return meta


def list_projects() -> list:
    out = []
    if not config.UPLOADS_DIR.exists():
        return out
    for d in config.UPLOADS_DIR.iterdir():
        m = load_meta(d.name) if d.is_dir() else None
        if m:
            out.append(m)
    return sorted(out, key=lambda m: m.get("created_at", 0), reverse=True)


def delete_project(pid: str) -> bool:
    if not valid_id(pid):
        return False
    found = False
    for d in (upload_dir(pid), output_dir(pid)):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            found = True
    return found


def cleanup_expired(max_age_hours: float = None) -> int:
    """Delete projects older than the retention period. Returns how many were removed."""
    max_age = (max_age_hours if max_age_hours is not None else config.RETENTION_HOURS) * 3600
    now, removed = time.time(), 0
    for m in list_projects():
        if m.get("status") in ("queued", "processing"):
            continue
        if now - m.get("updated_at", m.get("created_at", now)) > max_age:
            removed += delete_project(m["id"])
    # orphan output folders with no upload folder
    if config.OUTPUTS_DIR.exists():
        for d in config.OUTPUTS_DIR.iterdir():
            if d.is_dir() and valid_id(d.name) and not upload_dir(d.name).exists():
                shutil.rmtree(d, ignore_errors=True)
    return removed


def recover_interrupted():
    """Jobs that were running when the server stopped can never finish: mark them failed."""
    for m in list_projects():
        if m.get("status") in ("queued", "processing"):
            update_meta(m["id"], status="failed", error="The server restarted before this restoration finished. Please retry.")
