"""Loads each model once, on first use, and keeps it in memory for every later request."""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # run any op MPS lacks on the CPU instead of failing

import threading  # noqa: E402

import spandrel_extra_arches  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402

spandrel_extra_arches.install()   # adds DDColor to spandrel


def pick_device() -> torch.device:
    want = config.DEVICE
    if want == "cuda" or (want == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    if want == "mps" or (want == "auto" and torch.backends.mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")


def _detector(d):
    from models.damage_detector import DamageDetector
    return DamageDetector(d)


def _inpainter(d):
    from models.inpainter import Inpainter
    return Inpainter(d)


def _faces(d):
    from models.face_restorer import FaceRestorer
    return FaceRestorer(d)


def _enhancer(file):
    def load(d):
        from models.enhancer import Enhancer
        return Enhancer(d, file)
    return load


def _colorizer(file):
    def load(d):
        from models.colorizer import Colorizer
        return Colorizer(d, file)
    return load


# name -> (loader, weight files it needs, short description)
MODELS = {
    "damage_detector": (_detector, ["bopbtl_scratch_detector.pt"], "Scratch & dust detection (Microsoft BOPBTL U-Net)"),
    "inpainter": (_inpainter, ["big-lama.pth"], "Inpainting (Big-LaMa)"),
    "face_restorer": (_faces, ["GFPGANv1.4.pth", "detection_Resnet50_Final.pth", "parsing_parsenet.pth"],
                      "Face restoration (GFPGAN v1.4 + RetinaFace)"),
    "enhancer_gpu": (_enhancer("RealESRGAN_x2plus.pth"), ["RealESRGAN_x2plus.pth"], "Enhancement (Real-ESRGAN x2plus)"),
    "enhancer_cpu": (_enhancer("realesr-general-x4v3.pth"), ["realesr-general-x4v3.pth"],
                     "Enhancement, fast (Real-ESRGAN general-x4v3)"),
    "colorizer_fast": (_colorizer("ddcolor_paper_tiny.pth"), ["ddcolor_paper_tiny.pth"], "Colorization (DDColor tiny)"),
    "colorizer_quality": (_colorizer("ddcolor_modelscope.pth"), ["ddcolor_modelscope.pth"],
                          "Colorization, high quality (DDColor large) - optional download"),
}


class Registry:
    def __init__(self):
        self.device = pick_device()
        self._models, self._errors = {}, {}
        self._lock = threading.Lock()

    def enhancer_name(self) -> str:
        return "enhancer_cpu" if self.device.type == "cpu" else "enhancer_gpu"

    def available(self, name: str) -> bool:
        return all((config.WEIGHTS_DIR / f).exists() for f in MODELS[name][1])

    def get(self, name: str):
        with self._lock:
            if name not in self._models:
                if not self.available(name):
                    missing = [f for f in MODELS[name][1] if not (config.WEIGHTS_DIR / f).exists()]
                    raise FileNotFoundError(f"Missing weights for {name}: {', '.join(missing)}. "
                                            "Run scripts/download_weights.py")
                try:
                    self._models[name] = MODELS[name][0](self.device)
                    self._errors.pop(name, None)
                except Exception as e:
                    self._errors[name] = f"{type(e).__name__}: {e}"
                    raise
            return self._models[name]

    def preload(self, names=None):
        """Load the default models in the background so the first restoration is fast."""
        names = names or ["damage_detector", "inpainter", "face_restorer", self.enhancer_name(), "colorizer_fast"]
        for n in names:
            try:
                self.get(n)
            except Exception:
                pass   # recorded in _errors and shown by /api/health

    def status(self) -> dict:
        out = {}
        for name, (_, files, desc) in MODELS.items():
            out[name] = {"description": desc, "weights_present": self.available(name),
                         "loaded": name in self._models, "error": self._errors.get(name)}
            source = getattr(self._models.get(name), "source", None)   # e.g. pretrained vs fine-tuned detector
            if source:
                out[name]["source"] = source
        return out
