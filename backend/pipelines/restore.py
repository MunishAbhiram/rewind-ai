"""The automatic restoration pipeline.

    detect damage -> fill damage -> fix tone -> restore faces -> enhance -> colorize (optional) -> save

Each step decides for itself whether it is needed, and records what it did. If a step
fails, the error is recorded and the pipeline continues with the image from the previous
step, so one broken model never loses the whole restoration.
"""
import time
import traceback
from dataclasses import asdict, dataclass

import cv2
import numpy as np

import config
from utils import storage, tone
from utils.image_io import read_image, resize_long, write_png, write_thumb

STEPS = [
    ("detect", "Assessing damage"),
    ("inpaint", "Reconstructing damaged areas"),
    ("tone", "Correcting fading"),
    ("faces", "Restoring faces"),
    ("enhance", "Enhancing detail"),
    ("colorize", "Colorizing"),
    ("save", "Saving result"),
]


@dataclass
class Options:
    auto_detect: bool = True        # run the damage detector (a manual mask can be added either way)
    inpaint: bool = True
    tone: bool = True
    faces: bool = True
    enhance: bool = True
    upscale: int = 2                # 1 = clean up only, 2 = double resolution
    colorize: bool = False          # off by default: only when the user asks
    color_model: str = "fast"       # fast | quality
    face_strength: float = 1.0      # 0..1, how much of the GFPGAN face to use

    @classmethod
    def parse(cls, raw: dict) -> "Options":
        raw = raw or {}
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown option(s): {', '.join(sorted(unknown))}")
        o = cls()
        for k in ("auto_detect", "inpaint", "tone", "faces", "enhance", "colorize"):
            if k in raw:
                v = raw[k]
                if isinstance(v, str):
                    v = v.lower() in ("1", "true", "yes", "on")
                setattr(o, k, bool(v))
        if "upscale" in raw:
            o.upscale = int(raw["upscale"])
            if o.upscale not in (1, 2):
                raise ValueError("upscale must be 1 or 2")
        if "color_model" in raw:
            if raw["color_model"] not in ("fast", "quality"):
                raise ValueError("color_model must be 'fast' or 'quality'")
            o.color_model = raw["color_model"]
        if "face_strength" in raw:
            o.face_strength = float(raw["face_strength"])
            if not 0 <= o.face_strength <= 1:
                raise ValueError("face_strength must be between 0 and 1")
        return o


class Progress:
    """Writes step-by-step progress into the project's meta.json so the frontend can poll it."""

    def __init__(self, pid: str):
        self.pid = pid
        self.steps = [{"key": k, "label": label, "status": "pending", "detail": None, "seconds": None}
                      for k, label in STEPS]
        self._t0 = None

    def _push(self, **extra):
        done = sum(s["status"] in ("done", "skipped", "failed") for s in self.steps)
        storage.update_meta(self.pid, steps=self.steps, progress=round(100 * done / len(self.steps)), **extra)

    def _step(self, key):
        return next(s for s in self.steps if s["key"] == key)

    def start(self, key):
        self._step(key)["status"] = "running"
        self._t0 = time.perf_counter()
        self._push(current_step=key)

    def finish(self, key, status, detail=None):
        s = self._step(key)
        s.update(status=status, detail=detail)
        if status != "skipped" and self._t0 is not None:
            s["seconds"] = round(time.perf_counter() - self._t0, 2)
        self._t0 = None
        self._push()


def run(pid: str, options: Options, registry) -> dict:
    up, out_dir = storage.upload_dir(pid), storage.output_dir(pid)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = storage.load_meta(pid)
    mono = meta["info"]["is_monochrome"]
    p = Progress(pid)
    storage.update_meta(pid, status="processing", error=None, options=asdict(options), started_at=time.time())
    t_start = time.perf_counter()

    img = read_image(up / "original.png")
    orig_h, orig_w = img.shape[:2]
    img, work_scale = resize_long(img, config.WORK_MAX_SIDE)
    h, w = img.shape[:2]
    warnings = []
    if work_scale < 1:
        warnings.append(f"Large photo processed at {w}x{h} (original {orig_w}x{orig_h}).")

    def attempt(key, fn):
        """Run one step; on error record it and keep the previous image."""
        p.start(key)
        try:
            status, detail = fn()
            p.finish(key, status, detail)
        except Exception as e:
            traceback.print_exc()
            p.finish(key, "failed", f"{type(e).__name__}: {e}")
            warnings.append(f"{dict(STEPS)[key]} failed and was skipped.")

    # 1. detect damage ---------------------------------------------------------------
    mask = np.zeros((h, w), np.uint8)

    def detect():
        nonlocal mask
        notes = []
        if options.auto_detect:
            det = registry.get("damage_detector")
            mask = det(img)
            notes.append(f"{100 * (mask > 0).mean():.2f}% flagged by {det.source} detector")
        manual = up / "manual_mask.png"
        if manual.exists():
            m = read_image(manual, cv2.IMREAD_GRAYSCALE)
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = np.maximum(mask, np.where(m > 127, 255, 0).astype(np.uint8))
            notes.append("manual mask added")
        if not notes:
            return "skipped", "Automatic detection off and no manual mask"
        write_png(out_dir / "mask.png", mask)
        return "done", "; ".join(notes) + f" (total {100 * (mask > 0).mean():.2f}% of pixels)"

    attempt("detect", detect)

    # 2. inpaint -----------------------------------------------------------------------
    def inpaint():
        nonlocal img
        frac = (mask > 0).mean()
        if not options.inpaint:
            return "skipped", "Turned off"
        if frac < config.MIN_DAMAGE_FRACTION:
            return "skipped", "No significant damage found"
        img = registry.get("inpainter")(img, mask)
        return "done", f"Reconstructed {100 * frac:.2f}% of the image"

    attempt("inpaint", inpaint)

    # 3. tone ------------------------------------------------------------------------------
    def fix_tone():
        nonlocal img
        if not options.tone:
            return "skipped", "Turned off"
        before = tone.measure(img)
        img = tone.correct(img, monochrome=mono)
        kind = "black-and-white" if mono else "colour"
        return "done", f"{kind} photo, brightness range {before['dynamic_range']} -> {tone.measure(img)['dynamic_range']}"

    attempt("tone", fix_tone)

    # 4. faces -----------------------------------------------------------------------------
    def faces():
        nonlocal img
        if not options.faces:
            return "skipped", "Turned off"
        restored, n = registry.get("face_restorer")(img, strength=options.face_strength)
        if n == 0:
            return "skipped", "No faces detected"
        img = restored
        if mono:   # GFPGAN can add a faint skin tint; keep a B&W photo B&W until colorization
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return "done", f"{n} face{'s' if n != 1 else ''} restored"

    attempt("faces", faces)

    # 5. enhance ---------------------------------------------------------------------------
    def enhance():
        nonlocal img
        if not options.enhance:
            return "skipped", "Turned off"
        scale = options.upscale
        if max(img.shape[:2]) * scale > config.OUTPUT_MAX_SIDE:
            scale = max(1.0, config.OUTPUT_MAX_SIDE / max(img.shape[:2]))
        name = registry.enhancer_name()
        enh = registry.get(name)
        img = enh(img, scale=scale)
        if mono:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return "done", f"{enh.name}, x{scale:g} -> {img.shape[1]}x{img.shape[0]}"

    attempt("enhance", enhance)

    # 6. colorize ---------------------------------------------------------------------------
    def colorize():
        nonlocal img
        if not options.colorize:
            return "skipped", "Not requested"
        name = "colorizer_quality" if options.color_model == "quality" else "colorizer_fast"
        if name == "colorizer_quality" and not registry.available(name):
            name = "colorizer_fast"
            warnings.append("High-quality colour model not downloaded; used the fast one.")
        img = registry.get(name)(img)
        note = "" if mono else " (photo already had colour; it was re-coloured)"
        return "done", f"DDColor {'large' if name.endswith('quality') else 'tiny'}{note}"

    attempt("colorize", colorize)

    # 7. save --------------------------------------------------------------------------------
    p.start("save")
    write_png(out_dir / "result.png", img)
    write_thumb(out_dir / "result_thumb.jpg", img)
    p.finish("save", "done", f"{img.shape[1]}x{img.shape[0]} PNG")

    failed = [s["key"] for s in p.steps if s["status"] == "failed"]
    result = {"width": img.shape[1], "height": img.shape[0], "seconds": round(time.perf_counter() - t_start, 2),
              "device": registry.device.type, "has_mask": (out_dir / "mask.png").exists()}
    return storage.update_meta(pid, status="done", progress=100, current_step=None, result=result,
                               warnings=warnings, failed_steps=failed, finished_at=time.time())
