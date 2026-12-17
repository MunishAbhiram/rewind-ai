"""Inpainting with pretrained Big-LaMa. Only masked pixels change; the rest of the photo is kept exactly."""
import cv2
import numpy as np
import spandrel
import torch

import config
from utils.image_io import mask_tensor, resize_long, to_bgr, to_tensor


class Inpainter:
    def __init__(self, device):
        self.model = spandrel.ModelLoader(device="cpu").load_from_file(config.WEIGHTS_DIR / "big-lama.pth")
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray, mask: np.ndarray, dilate_px: int = 2) -> np.ndarray:
        h, w = bgr.shape[:2]
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, k)                 # cover the soft edges of scratches too

        # LaMa runs at <= INPAINT_MAX_SIDE; the fill is then scaled back and pasted into the full-res photo
        small, s = resize_long(bgr, config.INPAINT_MAX_SIDE)
        small_mask = mask if s == 1 else cv2.resize(mask, small.shape[1::-1], interpolation=cv2.INTER_AREA)
        small_mask = np.where(small_mask > 0, 255, 0).astype(np.uint8)   # never lose thin scratches when shrinking
        filled = to_bgr(self.model(to_tensor(small, self.device), mask_tensor(small_mask, self.device)))
        if s != 1:
            filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)

        alpha = mask.astype(np.float32) / 255
        alpha = np.maximum(alpha, cv2.GaussianBlur(alpha, (0, 0), 1.0))[..., None]   # feathered seam
        return (bgr * (1 - alpha) + filled * alpha).round().astype(np.uint8)
