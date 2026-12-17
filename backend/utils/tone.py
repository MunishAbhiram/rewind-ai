"""Classical tone correction for fading and yellowing (no deep learning needed for this part).

Fading shows up as a compressed brightness range (greyish blacks, dull whites). It is fixed
with percentile auto-levels plus gentle local contrast (CLAHE) on the lightness channel only.

Colour prints get the *same* levels on all three channels. Phase 4 found that stretching each
channel separately (classic auto white balance) gave a real scan a cold blue cast: on old
photos it cannot tell a faded dye from the photo's genuine colours, so we leave hue alone.
"""
import cv2
import numpy as np


def _levels(ch: np.ndarray, lo_pct=0.5, hi_pct=99.5, max_gain=2.5) -> np.ndarray:
    """Stretch [lo, hi] percentiles to [0, 255]. For a colour image, the percentiles are taken over
    all channels together, so every channel gets the same gain and colour balance is unchanged."""
    lo, hi = np.percentile(ch, [lo_pct, hi_pct])
    if hi - lo < 1:
        return ch
    gain = min(255.0 / (hi - lo), max_gain)          # cap so nearly-flat images are not blown out
    return np.clip((ch.astype(np.float32) - lo) * gain, 0, 255).astype(np.uint8)


def measure(bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray, [0.5, 99.5])
    return {"dynamic_range": int(hi - lo), "faded": bool(hi - lo < 200)}


def correct(bgr: np.ndarray, monochrome: bool, clahe_clip: float = 1.5) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    if monochrome:
        # B&W / sepia print: drop the paper tint, stretch the tones
        g = _levels(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        return cv2.cvtColor(clahe.apply(g), cv2.COLOR_GRAY2BGR)
    # colour print: one shared stretch (keeps the colour balance), then local contrast on lightness
    lab = cv2.cvtColor(_levels(bgr), cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
