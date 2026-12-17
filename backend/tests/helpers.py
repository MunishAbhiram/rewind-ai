import io
import os
import time
from pathlib import Path

import cv2
import numpy as np
from skimage import data as skdata

from utils.synthetic_damage import degrade

TMP = Path(os.environ["REWIND_UPLOADS_DIR"]).parent


def png(bgr):
    return cv2.imencode(".png", bgr)[1].tobytes()


def jpg(bgr, q=92):
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


ASTRONAUT = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)      # 512x512 portrait, one face
COFFEE = cv2.cvtColor(skdata.coffee(), cv2.COLOR_RGB2BGR)            # 400x600, no face
DAMAGED_PORTRAIT = degrade(ASTRONAUT, seed=11, tear=True).image      # B&W, faded, scratched, dusty, torn


def upload(client, data, name):
    return client.post("/api/projects", data={"image": (io.BytesIO(data), name)},
                       content_type="multipart/form-data")


def wait_done(client, pid, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = client.get(f"/api/projects/{pid}").get_json()
        if m["status"] in ("done", "failed"):
            return m
        time.sleep(0.25)
    raise TimeoutError(m)


def restore(client, pid, **options):
    r = client.post(f"/api/projects/{pid}/restore", json=options)
    assert r.status_code == 202, r.get_json()
    return wait_done(client, pid)


def step(meta, key):
    return next(s for s in meta["steps"] if s["key"] == key)


def decode(resp):
    return cv2.imdecode(np.frombuffer(resp.data, np.uint8), cv2.IMREAD_COLOR)
