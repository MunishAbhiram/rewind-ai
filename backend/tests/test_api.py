"""End-to-end API tests with the real models (no mocks).

    cd rewind-ai/backend
    .venv/bin/python -m pytest tests -v

Uses temporary upload/output folders, so real history is not touched.
Test photos are built from scikit-image's bundled public-domain images.
"""
import hashlib
import io
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from helpers import ASTRONAUT, COFFEE, DAMAGED_PORTRAIT, TMP, decode, jpg, png, step, upload, wait_done


# ------------------------------------------------------------------ health & validation
def test_health(client):
    r = client.get("/api/health").get_json()
    assert r["status"] == "ok" and r["ready"], r
    assert r["device"] in ("mps", "cuda", "cpu")


@pytest.mark.parametrize("data,name,msg", [
    (b"hello", "notes.txt", "Unsupported file type"),
    (b"", "empty.png", "empty"),
    (b"\x89PNG\r\n\x1a\n garbage", "broken.png", "incomplete"),
    (png(np.zeros((40, 40, 3), np.uint8)), "tiny.png", "too small"),
])
def test_upload_rejects_bad_files(client, data, name, msg):
    r = upload(client, data, name)
    assert r.status_code == 400 and msg in r.get_json()["error"], r.get_json()


def test_upload_without_file(client):
    assert client.post("/api/projects").status_code == 400


def test_unknown_project_and_bad_options(client):
    assert client.get("/api/projects/" + "0" * 32).status_code == 404
    assert client.get("/api/projects/../../etc").status_code == 404
    pid = upload(client, png(COFFEE), "c.png").get_json()["id"]
    r = client.post(f"/api/projects/{pid}/restore", json={"upscale": 8})
    assert r.status_code == 400 and "upscale" in r.get_json()["error"]
    r = client.post(f"/api/projects/{pid}/restore", json={"nonsense": True})
    assert r.status_code == 400


# ------------------------------------------------------------------ full restorations
def test_damaged_bw_portrait_full_pipeline(client):
    raw = jpg(DAMAGED_PORTRAIT)
    r = upload(client, raw, "grandma 1952.jpg")
    assert r.status_code == 201
    meta = r.get_json()
    pid = meta["id"]
    assert meta["info"]["is_monochrome"] is True
    assert meta["info"]["width"] == 512

    assert client.post(f"/api/projects/{pid}/restore", json={}).status_code == 202
    m = wait_done(client, pid)
    assert m["status"] == "done", m
    assert step(m, "detect")["status"] == "done"
    assert step(m, "inpaint")["status"] == "done"
    assert step(m, "tone")["status"] == "done"
    assert step(m, "faces")["status"] == "done" and "1 face" in step(m, "faces")["detail"]
    assert step(m, "enhance")["status"] == "done"
    assert step(m, "colorize")["status"] == "skipped"          # colorization is opt-in
    assert m["failed_steps"] == []
    assert (m["result"]["width"], m["result"]["height"]) == (1024, 1024)

    out = decode(client.get(f"/api/projects/{pid}/images/result"))
    assert out.shape == (1024, 1024, 3)
    b, g, rr = cv2.split(out.astype(int))
    assert max(np.abs(b - g).max(), np.abs(g - rr).max()) == 0   # B&W in -> B&W out unless colorize asked
    mask = decode(client.get(f"/api/projects/{pid}/images/mask"))
    assert mask.shape[:2] == (512, 512) and (mask > 0).mean() > 0.001

    # the uploaded file is kept byte-for-byte
    src = next(Path(os.environ["REWIND_UPLOADS_DIR"], pid).glob("source.*")).read_bytes()
    assert hashlib.sha256(src).digest() == hashlib.sha256(raw).digest()

    d = client.get(f"/api/projects/{pid}/images/result?download=1")
    assert "attachment" in d.headers["Content-Disposition"] and "grandma 1952_restored.png" in d.headers["Content-Disposition"]
    with open(TMP / "result_portrait.png", "wb") as f:
        f.write(d.data)


def test_retry_with_colorize_and_no_upscale(client):
    pid = upload(client, jpg(DAMAGED_PORTRAIT), "retry.jpg").get_json()["id"]
    client.post(f"/api/projects/{pid}/restore", json={})
    wait_done(client, pid)
    r = client.post(f"/api/projects/{pid}/restore", json={"colorize": True, "upscale": 1})
    assert r.status_code == 202 and r.get_json()["status"] == "queued"
    m = wait_done(client, pid)
    assert m["status"] == "done" and step(m, "colorize")["status"] == "done"
    out = decode(client.get(f"/api/projects/{pid}/images/result"))
    assert out.shape == (512, 512, 3)
    sat = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[..., 1].mean()
    assert sat > 20, sat                                        # really has colour now
    with open(TMP / "result_colorized.png", "wb") as f:
        f.write(client.get(f"/api/projects/{pid}/images/result").data)


def test_no_faces_photo_skips_face_step(client):
    pid = upload(client, png(COFFEE), "coffee.png").get_json()["id"]
    client.post(f"/api/projects/{pid}/restore", json={"enhance": False})
    m = wait_done(client, pid)
    assert m["status"] == "done"
    assert step(m, "faces")["status"] == "skipped" and step(m, "faces")["detail"] == "No faces detected"
    assert step(m, "enhance")["status"] == "skipped"
    assert m["info"]["is_monochrome"] is False


def test_manual_mask_only(client):
    img = ASTRONAUT.copy()
    cv2.rectangle(img, (60, 60), (140, 120), (255, 255, 255), -1)   # a white "missing corner"
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(mask, (58, 58), (142, 122), 255, -1)
    pid = upload(client, png(img), "hole.png").get_json()["id"]
    r = client.post(f"/api/projects/{pid}/restore",
                    data={"options": '{"auto_detect": false, "faces": false, "enhance": false, "tone": false}',
                          "mask": (io.BytesIO(png(mask)), "mask.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 202, r.get_json()
    m = wait_done(client, pid)
    assert step(m, "detect")["detail"].startswith("manual mask added")
    assert step(m, "inpaint")["status"] == "done"
    out = decode(client.get(f"/api/projects/{pid}/images/result"))
    assert out[70:110, 70:130].mean() < 240                        # the white hole was filled
    assert np.array_equal(out[300:, 300:], img[300:, 300:])        # far-away pixels untouched


def test_conflict_while_running(client):
    pid = upload(client, png(ASTRONAUT), "busy.png").get_json()["id"]
    client.post(f"/api/projects/{pid}/restore", json={})
    r = client.post(f"/api/projects/{pid}/restore", json={})
    assert r.status_code == 409
    assert client.delete(f"/api/projects/{pid}").status_code == 409
    wait_done(client, pid)


# ------------------------------------------------------------------ history
def test_history_and_delete(client):
    projects = client.get("/api/projects").get_json()["projects"]
    assert len(projects) >= 3
    assert projects == sorted(projects, key=lambda p: p["created_at"], reverse=True)
    pid = projects[0]["id"]
    assert client.get(f"/api/projects/{pid}/images/thumb").status_code == 200
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    assert client.get(f"/api/projects/{pid}").status_code == 404
    r = client.delete("/api/projects").get_json()
    assert r["deleted"] >= 1 and r["kept_running"] == []
    assert client.get("/api/projects").get_json()["projects"] == []


def test_cleanup_expired(client):
    from utils import storage
    pid = upload(client, png(COFFEE), "old.png").get_json()["id"]
    assert storage.cleanup_expired(max_age_hours=24) == 0
    time.sleep(0.05)
    assert storage.cleanup_expired(max_age_hours=0) >= 1
    assert storage.load_meta(pid) is None


def test_model_failure_is_isolated(client):
    """If one model crashes, that step is marked failed and the rest of the pipeline still finishes."""
    reg = client.application.extensions["rewind"]["registry"]
    real_get = reg.get

    def broken(name):
        if name == "face_restorer":
            raise RuntimeError("simulated out-of-memory")
        return real_get(name)

    reg.get = broken
    try:
        pid = upload(client, jpg(DAMAGED_PORTRAIT), "fail.jpg").get_json()["id"]
        client.post(f"/api/projects/{pid}/restore", json={})
        m = wait_done(client, pid)
    finally:
        reg.get = real_get
    assert m["status"] == "done"
    assert step(m, "faces")["status"] == "failed" and "simulated" in step(m, "faces")["detail"]
    assert step(m, "enhance")["status"] == "done" and m["failed_steps"] == ["faces"]
    assert any("Restoring faces failed" in w for w in m["warnings"])
    assert client.get(f"/api/projects/{pid}/images/result").status_code == 200
