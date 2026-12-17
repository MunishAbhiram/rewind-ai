"""Download every pretrained checkpoint Rewind AI uses, from its official source, and verify SHA-256.

    cd rewind-ai/backend
    .venv/bin/python scripts/download_weights.py            # required set (~1.3 GB download)
    .venv/bin/python scripts/download_weights.py --all      # + optional larger/alternative models

Idempotent: files that already exist with the right hash are skipped.
"""
import argparse
import hashlib
import io
import shutil
import sys
import zipfile
from pathlib import Path

import requests

W = Path(__file__).resolve().parents[1] / "weights"
GH = "https://github.com"
HF = "https://huggingface.co"

# name, url, sha256, required, note
WEIGHTS = [
    ("GFPGANv1.4.pth", f"{GH}/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
     "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad", True, "face restoration, Apache-2.0"),
    ("detection_Resnet50_Final.pth", f"{GH}/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
     "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d", True, "RetinaFace face detector, MIT"),
    ("parsing_parsenet.pth", f"{GH}/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
     "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2", True, "face parsing for paste-back, MIT"),
    ("RealESRGAN_x2plus.pth", f"{GH}/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
     "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb", True, "x2 enhancement, BSD-3"),
    ("realesr-general-x4v3.pth", f"{GH}/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
     "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292", True, "fast CPU-friendly SR, BSD-3"),
    ("ddcolor_paper_tiny.pth", f"{HF}/piddnad/ddcolor_paper_tiny/resolve/main/pytorch_model.bin",
     "8a1277bc90a1bfbb6d2d83933a9a6bc821931879ca93e26e4fcec12165d41fce", True, "colorization (fast), Apache-2.0"),
    ("bopbtl_scratch_detector.pt",
     f"{GH}/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip"
     "#checkpoints/detection/FT_Epoch_latest.pt",
     "b2d7ab04e9b3885c6b1991bb7a0b823129dd6e3ac078a9fd059ebd2a7ba59a95", True,
     "scratch detection, MIT (one member read from a 1.9 GB zip by HTTP range requests)"),
    ("big-lama.ckpt", f"{HF}/smartywu/big-lama/resolve/main/big-lama.zip#big-lama/models/best.ckpt",
     "fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423", True,
     "inpainting, Apache-2.0 (link from advimman/lama README); converted to big-lama.pth"),
    ("ddcolor_modelscope.pth", f"{HF}/piddnad/ddcolor_modelscope/resolve/main/pytorch_model.bin",
     "d81711971ec59200da26d5e8a1afae8dd3778d495ea8ad7a7dadc769f403f7e7", False,
     "colorization (best quality, 870 MB), Apache-2.0"),
    ("RealESRGAN_x4plus.pth", f"{GH}/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
     "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1", False, "x4 enhancement, BSD-3"),
]


class _RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, so zipfile can pull a single member."""

    def __init__(self, url):
        self.url = requests.head(url, allow_redirects=True, timeout=60).url
        self.size = int(requests.head(self.url, timeout=60).headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120).content
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, url, digest):
    dst = W / name
    if dst.exists() and sha256(dst) == digest:
        print(f"  ok (cached)  {name}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    base, _, member = url.partition("#")
    print(f"  downloading  {name}")
    if member:
        with zipfile.ZipFile(io.BufferedReader(_RangeFile(base), buffer_size=1 << 22)) as z, \
                z.open(member) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 22)
    else:
        with requests.get(base, stream=True, timeout=120) as r, open(tmp, "wb") as out:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 22):
                out.write(chunk)
    got = sha256(tmp)
    if got != digest:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {name}: {got}")
    tmp.rename(dst)
    print(f"  verified     {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also fetch optional models")
    a = ap.parse_args()
    W.mkdir(parents=True, exist_ok=True)
    for name, url, digest, required, note in WEIGHTS:
        if required or a.all:
            fetch(name, url, digest)
    lama = W / "big-lama.pth"
    if not lama.exists():
        sys.path.insert(0, str(Path(__file__).parent))
        from convert_lama_checkpoint import main as convert
        convert(W / "big-lama.ckpt", lama)
    print("all weights ready in", W)


if __name__ == "__main__":
    main()
