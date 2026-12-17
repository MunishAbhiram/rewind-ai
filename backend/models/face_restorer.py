"""Face restoration with pretrained GFPGAN v1.4.

Same procedure as the official `gfpgan` package: RetinaFace finds faces, each face is
aligned to a 512x512 crop, GFPGAN restores it, and ParseNet builds a soft mask to blend
the restored face back into the photo.
"""
import cv2
import numpy as np
import spandrel
import torch
from facexlib.utils.face_restoration_helper import FaceRestoreHelper

import config
from utils.image_io import to_bgr, to_tensor


class FaceRestorer:
    def __init__(self, device):
        self.model = spandrel.ModelLoader(device="cpu").load_from_file(config.WEIGHTS_DIR / "GFPGANv1.4.pth")
        self.model.to(device).eval()
        self.helper = FaceRestoreHelper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                        save_ext="png", use_parse=True, device=device,
                                        model_rootpath=str(config.WEIGHTS_DIR))
        self.device = device

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray, strength: float = 1.0):
        """Returns (image, number_of_faces_restored). With no faces the input comes back unchanged."""
        h = self.helper
        h.clean_all()
        h.read_image(bgr)
        short = min(bgr.shape[:2])
        n = h.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5,
                                   resize=640 if short > 640 else None)   # detect on a smaller copy for speed
        if n == 0:
            return bgr, 0
        h.align_warp_face()
        for face in h.cropped_faces:
            x = to_tensor(face, self.device) * 2 - 1                # GFPGAN expects [-1, 1]
            y = self.model.model(x, return_rgb=False)[0]
            restored = to_bgr((y + 1) / 2)
            if strength < 1:                                        # optional: keep some of the original face
                restored = cv2.addWeighted(restored, strength, face, 1 - strength, 0)
            h.add_restored_face(restored)
        h.get_inverse_affine(None)
        out = h.paste_faces_to_input_image(upsample_img=bgr)
        return np.clip(out, 0, 255).astype(np.uint8), n
