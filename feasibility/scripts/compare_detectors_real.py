"""Compare the pretrained and fine-tuned damage detectors on the real old photographs (no ground truth),
and on clean photos (where every flagged pixel is a false alarm).

    cd rewind-ai/backend
    .venv/bin/python ../feasibility/scripts/compare_detectors_real.py

Writes feasibility/real_photos/results/detectors_<photo>.jpg (original | pretrained mask | fine-tuned mask)
and docs/phase5_real_detectors.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))
from models.damage_detector import DamageDetector  # noqa: E402
from utils.image_io import read_image  # noqa: E402

ROOT = BACKEND.parent
PHOTOS = ROOT / "feasibility/real_photos"
OUT = PHOTOS / "results"
CLEAN = ROOT / "data/div2k_valid50"


def overlay(bgr, mask):
    o = bgr.copy()
    o[mask > 0] = (0.35 * o[mask > 0] + 0.65 * np.array([40, 60, 230])).astype(np.uint8)   # damage in red
    return o


def panel(img, label, h=600):
    img = cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
    bar = np.full((40, img.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    w = BACKEND / "weights"
    dets = {"pretrained": DamageDetector(dev, weights=w / "bopbtl_scratch_detector.pt"),
            "fine-tuned": DamageDetector(dev, weights=w / "damage_detector_finetuned.pth")}
    OUT.mkdir(exist_ok=True)
    real = {}
    for f in sorted(PHOTOS.glob("*.jpg")):
        bgr = read_image(f)
        masks = {k: d(bgr) for k, d in dets.items()}
        real[f.stem] = {k: round(float((m > 0).mean()) * 100, 2) for k, m in masks.items()}
        row = [panel(bgr, "original")] + [panel(overlay(bgr, m), f"{k}: {real[f.stem][k]:.2f}% flagged")
                                          for k, m in masks.items()]
        cv2.imwrite(str(OUT / f"detectors_{f.stem}.jpg"), np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f.stem, real[f.stem], flush=True)

    clean = {k: [] for k in dets}
    for f in sorted(CLEAN.glob("*.png")):
        bgr = cv2.imread(str(f))
        for k, d in dets.items():
            clean[k].append(float((d(bgr) > 0).mean()) * 100)
    clean_summary = {k: {"mean_percent": round(float(np.mean(v)), 3), "max_percent": round(float(np.max(v)), 3)}
                     for k, v in clean.items()}
    print("clean photos, % wrongly flagged:", clean_summary)
    (ROOT / "docs/phase5_real_detectors.json").write_text(json.dumps(
        {"real_photos_percent_flagged": real, "clean_div2k_valid_percent_flagged": clean_summary,
         "note": "real photos have no ground truth; judge the saved overlays by eye"}, indent=2))


if __name__ == "__main__":
    main()
