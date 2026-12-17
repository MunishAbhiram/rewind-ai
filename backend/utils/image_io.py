"""Image validation, conversion between numpy (OpenCV BGR uint8) and torch, resizing and tiling."""
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

import config

Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS


class ValidationError(ValueError):
    """Raised for uploads the user should be told about (bad type, size, corrupt file...)."""


def validate_and_decode(data: bytes, filename: str):
    """Check an upload and return (bgr_uint8, info). Never modifies `data`."""
    ext = Path(filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise ValidationError(f"Unsupported file type '{ext or 'none'}'. "
                              f"Use one of: {', '.join(sorted(config.ALLOWED_EXTENSIONS))}.")
    if not data:
        raise ValidationError("The file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValidationError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()                       # detects truncated / corrupt files
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img = ImageOps.exif_transpose(img)       # respect camera/scanner orientation
        mode = img.mode
        img = _to_rgb8(img)
    except Image.DecompressionBombError:
        raise ValidationError(f"Image has more than {config.MAX_PIXELS // 1_000_000} megapixels.")
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        if "truncated" in str(e).lower():
            raise ValidationError("The file is incomplete (truncated). Try exporting or downloading it again.")
        raise ValidationError(f"The file is not a readable image ({e.__class__.__name__}).")
    w, h = img.size
    if w * h > config.MAX_PIXELS:       # Pillow itself only refuses images above 2x its limit
        raise ValidationError(f"Image has more than {config.MAX_PIXELS // 1_000_000} megapixels ({w}x{h}).")
    if min(w, h) < config.MIN_SIDE:
        raise ValidationError(f"Image is too small ({w}x{h}); the shorter side must be at least {config.MIN_SIDE} px.")
    if max(w, h) > config.MAX_SIDE:
        raise ValidationError(f"Image is too large ({w}x{h}); the longer side must be at most {config.MAX_SIDE} px.")
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    info = {"width": w, "height": h, "format": fmt, "mode": mode, "size_bytes": len(data),
            "is_monochrome": is_monochrome(bgr)}
    return bgr, info


def _to_rgb8(img: Image.Image) -> Image.Image:
    """Any Pillow mode -> 8-bit RGB, without the two classic pitfalls:
    * 16/32-bit greyscale (common from flatbed scanners) is scaled down, not clipped to white;
    * transparency is flattened onto white instead of exposing whatever colour hides under it."""
    if img.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        a = np.asarray(img, dtype=np.float64)
        top = 65535.0 if a.max() > 255 else 255.0
        return Image.fromarray(np.clip(a / top * 255.0 + 0.5, 0, 255).astype(np.uint8)).convert("RGB")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return img.convert("RGB")


def is_monochrome(bgr: np.ndarray) -> bool:
    """True for black-and-white and sepia/toned prints: almost all colour is a single uniform cast."""
    small, _ = resize_long(bgr, 512)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum = lab[..., 0]
    # Smooth the colour channels first: grain and scanner noise put random colour on single pixels,
    # which made noisy sepia prints look like colour photos (Phase 5: 0 of 50 detected before, 50 of 50 after).
    # Real colour differences cover areas, so they survive the smoothing.
    a = cv2.GaussianBlur(lab[..., 1] - 128, (0, 0), 1.5)
    b = cv2.GaussianBlur(lab[..., 2] - 128, (0, 0), 1.5)
    # Only midtones count: white scratches, tears and black specks are neutral grey on a sepia
    # print and would otherwise look like "colour" (measured: 7.6 with them, 5.4 without).
    mid = (lum > 40) & (lum < 215)
    if mid.mean() < 0.05:
        mid = np.ones_like(mid)
    a, b = a[mid], b[mid]
    # subtract the overall tint (sepia), then measure how much colour varies across the photo.
    # Measured (Phase 5, 50 DIV2K photos): damaged noisy sepia <= 5.8; colour photos median 31,
    # only 2 of 50 below 7 (both nearly colourless scenes).
    spread = np.sqrt((a - np.median(a)) ** 2 + (b - np.median(b)) ** 2)
    return bool(np.percentile(spread, 95) < 7.0)


def resize_long(img: np.ndarray, max_side: int, interp=cv2.INTER_AREA):
    """Downscale so the longer side is at most max_side. Returns (image, scale)."""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp), s


def to_tensor(bgr: np.ndarray, device) -> torch.Tensor:
    """BGR uint8 HxWx3 -> RGB float (1,3,H,W) in [0,1]."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(device)


def gray_tensor(bgr: np.ndarray, device) -> torch.Tensor:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return torch.from_numpy(g)[None, None].float().div(255).to(device)


def mask_tensor(mask: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy((mask > 127).astype(np.float32))[None, None].to(device)


def to_bgr(t: torch.Tensor) -> np.ndarray:
    a = t.detach().squeeze(0).clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
    return cv2.cvtColor((a * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def run_tiled(fn, x: torch.Tensor, scale: int, tile: int = 512, overlap: int = 64) -> torch.Tensor:
    """Run an image->image model tile by tile so large photos fit in memory.

    Tiles overlap by `overlap` px and are cross-faded with linear ramps. Without blending, a GAN
    restorer makes different choices in neighbouring tiles (e.g. smoothing one, sharpening the next),
    which shows up as visible rectangles on real scans (found in Phase 4 on a halftone print)."""
    _, c, h, w = x.shape
    if h <= tile and w <= tile:
        return fn(x)
    step = tile - overlap

    def starts(n):
        s = list(range(0, max(n - tile, 0) + 1, step))
        if s[-1] + tile < n:
            s.append(n - tile)
        return s

    out = wsum = None
    ramp = overlap * scale
    r = torch.linspace(0.0, 1.0, ramp + 2, device=x.device)[1:-1]
    for y0 in starts(h):
        for x0 in starts(w):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            res = fn(x[:, :, y0:y1, x0:x1])
            wy = torch.ones((y1 - y0) * scale, device=res.device, dtype=res.dtype)
            wx = torch.ones((x1 - x0) * scale, device=res.device, dtype=res.dtype)
            if y0 > 0:
                wy[:ramp] = r
            if y1 < h:
                wy[-ramp:] = torch.minimum(wy[-ramp:], r.flip(0))
            if x0 > 0:
                wx[:ramp] = r
            if x1 < w:
                wx[-ramp:] = torch.minimum(wx[-ramp:], r.flip(0))
            wgt = (wy[:, None] * wx[None, :])[None, None]
            if out is None:
                out = torch.zeros((1, res.shape[1], h * scale, w * scale), dtype=res.dtype, device=res.device)
                wsum = torch.zeros((1, 1, h * scale, w * scale), dtype=res.dtype, device=res.device)
            out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += res * wgt
            wsum[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += wgt
    return out / wsum.clamp_min(1e-6)


def write_png(path: Path, bgr: np.ndarray):
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"could not write {path}")


def write_thumb(path: Path, bgr: np.ndarray, side: int = 480):
    small, _ = resize_long(bgr, side)
    cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 85])


def read_image(path: Path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise OSError(f"could not read {path}")
    return img
