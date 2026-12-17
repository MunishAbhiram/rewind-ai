"""Colorization with pretrained DDColor.

DDColor predicts only the colour channels (a, b) at 512x512; they are scaled up and combined
with the photo's own full-resolution lightness, so no detail is lost.
"""
import numpy as np
import spandrel
import torch

import config
from utils.image_io import gray_tensor, to_bgr


class Colorizer:
    def __init__(self, device, weights_file: str):
        self.model = spandrel.ModelLoader(device="cpu").load_from_file(config.WEIGHTS_DIR / weights_file)
        self.model.model.input_size = (512, 512)   # from the official config.json of every DDColor release
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        return to_bgr(self.model(gray_tensor(bgr, self.device)))
