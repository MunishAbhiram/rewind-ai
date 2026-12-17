"""Damage detection: pretrained Microsoft BOPBTL scratch U-Net (or our fine-tuned version once it exists)."""
import cv2
import numpy as np
import torch

import config
from models.scratch_detector_arch import ScratchUNet
from utils.image_io import resize_long

PRETRAINED = "bopbtl_scratch_detector.pt"


class DamageDetector:
    def __init__(self, device, weights=None):
        """weights: explicit checkpoint path (used by the evaluation); default = fine-tuned if present."""
        finetuned = config.WEIGHTS_DIR / config.FINETUNED_DETECTOR
        if weights is not None:
            path = weights
        else:
            path = finetuned if finetuned.exists() else config.WEIGHTS_DIR / PRETRAINED
        self.source = "pretrained (Microsoft BOPBTL)" if path.name == PRETRAINED else "fine-tuned"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = ScratchUNet()
        net.load_state_dict(ckpt.get("model_state", ckpt), strict=True)
        self.net = net.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray, threshold: float = config.DAMAGE_THRESHOLD) -> np.ndarray:
        """Returns a uint8 mask (255 = damaged) with the same size as the input."""
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        small, _ = resize_long(gray, config.DETECT_MAX_SIDE)
        sh, sw = small.shape
        # U-Net needs multiples of 16, and at least 64 px so the 4x-downsampled bottleneck keeps >= 4 px
        # (a 3000x64 panorama would otherwise shrink to 16 px tall and crash). The mask is resized back anyway.
        sh16, sw16 = max(64, round(sh / 16) * 16), max(64, round(sw / 16) * 16)
        small = cv2.resize(small, (sw16, sh16), interpolation=cv2.INTER_AREA)
        x = (torch.from_numpy(small).float().div(255) - 0.5) / 0.5
        prob = torch.sigmoid(self.net(x[None, None].to(self.device)))[0, 0].float().cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (prob >= threshold).astype(np.uint8) * 255
        # drop isolated 1-2 px detections (noise), keep everything else
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= 3
        keep[0] = False
        return (keep[labels] * 255).astype(np.uint8)
