"""Run every photo in feasibility/real_photos/ through the live API (default and colorized),
record what each step reported, and build before/after sheets for visual review.

    cd rewind-ai/backend && .venv/bin/python app.py      # in one terminal
    .venv/bin/python ../feasibility/scripts/run_real_photos.py
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

API = "http://127.0.0.1:5050/api"
ROOT = Path(__file__).resolve().parents[1] / "real_photos"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def run(pid, opts):
    r = requests.post(f"{API}/projects/{pid}/restore", json=opts, timeout=30)
    r.raise_for_status()
    t0 = time.time()
    while True:
        m = requests.get(f"{API}/projects/{pid}", timeout=30).json()
        if m["status"] in ("done", "failed"):
            return m, time.time() - t0
        time.sleep(0.3)


def fetch(pid, kind):
    b = requests.get(f"{API}/projects/{pid}/images/{kind}", timeout=60).content
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def sheet(panels, labels, height=700):
    cells = []
    for img, lab in zip(panels, labels):
        s = height / img.shape[0]
        c = cv2.resize(img, (round(img.shape[1] * s), height), interpolation=cv2.INTER_AREA)
        c = cv2.copyMakeBorder(c, 34, 0, 0, 8, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(c, lab, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 230), 2, cv2.LINE_AA)
        cells.append(c)
    return np.hstack(cells)


rows = []
for f in sorted(ROOT.glob("*.jpg")):
    p = requests.post(f"{API}/projects", files={"image": (f.name, f.read_bytes())}, timeout=120).json()
    pid, info = p["id"], p["info"]
    m1, t1 = run(pid, {})
    restored = fetch(pid, "result")
    mask = fetch(pid, "mask")
    m2, t2 = run(pid, {"colorize": True, "color_model": "quality"})
    colour = fetch(pid, "result")
    orig = fetch(pid, "original")
    overlay = orig.copy()
    mk = cv2.resize(mask, (orig.shape[1], orig.shape[0]))[..., 0] > 127
    overlay[mk] = (0.4 * overlay[mk] + 0.6 * np.array([60, 80, 220])).astype(np.uint8)
    cv2.imwrite(str(OUT / f"{f.stem}_sheet.jpg"),
                sheet([orig, overlay, restored, colour], ["original", "detected damage", "restored", "restored + colour"]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    steps = {s["key"]: s for s in m1["steps"]}
    row = {
        "photo": f.name, "size": f"{info['width']}x{info['height']}", "mono": info["is_monochrome"],
        "status": m1["status"], "failed_steps": m1["failed_steps"], "time_s": round(t1, 1),
        "colorize_time_s": round(t2, 1), "colour_status": m2["status"],
        "result_size": f"{m1['result']['width']}x{m1['result']['height']}",
        "detect": steps["detect"]["detail"], "faces": steps["faces"]["detail"],
        "warnings": m1["warnings"],
    }
    rows.append(row)
    print(json.dumps(row), flush=True)

(OUT / "real_photos_report.json").write_text(json.dumps(rows, indent=2))
sys.exit(0 if all(r["status"] == "done" and not r["failed_steps"] for r in rows) else 1)
