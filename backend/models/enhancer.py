"""Enhancement (denoise + sharpen + upscale) with pretrained Real-ESRGAN.

RealESRGAN_x2plus is used on a GPU; the much lighter realesr-general-x4v3 is used on CPU
(Phase 1: 20 s vs about 2 s for a 1024 px photo). Large photos are processed in tiles.
"""
import cv2
import numpy as np
import spandrel
import torch

import config
from utils.image_io import run_tiled, to_bgr, to_tensor


class Enhancer:
    def __init__(self, device, weights_file: str):
        self.model = spandrel.ModelLoader(device="cpu").load_from_file(config.WEIGHTS_DIR / weights_file)
        self.model.to(device).eval()
        self.name = weights_file.rsplit(".", 1)[0]
        self.device = device

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray, scale: float = 2.0) -> np.ndarray:
        h, w = bgr.shape[:2]
        out = to_bgr(run_tiled(self.model, to_tensor(bgr, self.device), self.model.scale, tile=config.SR_TILE))
        want = (round(w * scale), round(h * scale))
        if (out.shape[1], out.shape[0]) != want:                     # e.g. x4 model asked for x2
            out = cv2.resize(out, want, interpolation=cv2.INTER_AREA)
        return out
