"""Synthetic old-photo degradation with pixel-exact ground-truth damage masks.

Used for (a) feasibility/evaluation, where the clean image is the ground truth,
and (b) the optional damage-segmentation training notebook.
All randomness goes through a seeded numpy Generator so results are reproducible.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Degraded:
    image: np.ndarray        # uint8 BGR, damaged photo
    mask: np.ndarray         # uint8 {0,255}, pixels destroyed by scratches/dust/tears
    clean_gray: np.ndarray   # uint8 BGR, aged-tone but undamaged (inpainting target)


def _scratches(mask, rng, n):
    h, w = mask.shape
    for _ in range(n):
        x0, y0 = rng.integers(0, w), rng.integers(0, h)
        length = rng.integers(min(h, w) // 4, min(h, w))
        angle = rng.uniform(-np.pi / 2.3, np.pi / 2.3) + np.pi / 2  # mostly vertical, like film/print scratches
        pts, x, y = [], float(x0), float(y0)
        for _ in range(12):  # slightly wandering polyline
            pts.append((int(x), int(y)))
            a = angle + rng.normal(0, 0.08)
            x += np.cos(a) * length / 12
            y += np.sin(a) * length / 12
        cv2.polylines(mask, [np.array(pts, np.int32)], False, 255, int(rng.integers(1, 4)), cv2.LINE_AA)


def _dust(mask, rng, n):
    h, w = mask.shape
    for _ in range(n):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        if rng.random() < 0.7:
            cv2.circle(mask, c, int(rng.integers(1, 4)), 255, -1, cv2.LINE_AA)
        else:  # hair/fibre
            ax = (int(rng.integers(4, 14)), int(rng.integers(1, 3)))
            cv2.ellipse(mask, c, ax, float(rng.uniform(0, 180)), 0, int(rng.integers(90, 300)), 255, 1, cv2.LINE_AA)


def _tear(mask, rng):
    h, w = mask.shape
    side = rng.integers(0, 4)
    depth = int(min(h, w) * rng.uniform(0.04, 0.10))
    pts = []
    for t in np.linspace(0, 1, 30):
        d = depth * (0.5 + rng.random())
        if side == 0:
            pts.append((int(t * w), int(d)))
        elif side == 1:
            pts.append((int(t * w), int(h - d)))
        elif side == 2:
            pts.append((int(d), int(t * h)))
        else:
            pts.append((int(w - d), int(t * h)))
    corner = {0: [(w, 0), (0, 0)], 1: [(w, h), (0, h)], 2: [(0, h), (0, 0)], 3: [(w, h), (w, 0)]}[int(side)]
    cv2.fillPoly(mask, [np.array(pts + corner, np.int32)], 255)


def degrade(bgr: np.ndarray, seed: int = 0, scratches: int = 6, dust: int = 120, tear: bool = False,
            grayscale: bool = True, fade: float = 0.35, noise_sigma: float = 6.0, blur: float = 0.8) -> Degraded:
    rng = np.random.default_rng(seed)
    img = bgr.astype(np.float32)
    if grayscale:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        img = np.stack([g] * 3, -1)
    # fading: lift blacks, lower contrast, warm/sepia cast
    img = img * (1 - fade) + 255 * fade * 0.55
    img *= np.array([0.86, 0.95, 1.05], np.float32)  # BGR -> yellowed paper
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img += rng.normal(0, noise_sigma, img.shape).astype(np.float32)
    clean_aged = np.clip(img, 0, 255).astype(np.uint8)

    mask = np.zeros(bgr.shape[:2], np.uint8)
    _scratches(mask, rng, scratches)
    _dust(mask, rng, dust)
    if tear:
        _tear(mask, rng)
    out = clean_aged.astype(np.float32)
    m = (mask.astype(np.float32) / 255)[..., None]
    # damage is mostly bright (emulsion loss), some dark (dirt)
    tone = np.where(rng.random(mask.shape) < 0.8, 235.0, 35.0)[..., None]
    out = out * (1 - m) + tone * m
    return Degraded(np.clip(out, 0, 255).astype(np.uint8), (mask > 60).astype(np.uint8) * 255, clean_aged)
