"""Phase 4 edge cases: unusual files, extreme sizes, concurrency, restarts and CPU-only inference.

    cd rewind-ai/backend
    .venv/bin/python -m pytest tests/test_edge_cases.py -v
"""
import io
import json
import time

import cv2
import numpy as np
import pytest
import torch
from helpers import ASTRONAUT, COFFEE, DAMAGED_PORTRAIT, decode, jpg, png, restore, step, upload, wait_done
from PIL import Image
from skimage import data as skdata


def pil_bytes(img, fmt, **kw):
    b = io.BytesIO()
    img.save(b, fmt, **kw)
    return b.getvalue()


RGB = cv2.cvtColor(ASTRONAUT, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ file formats
def test_16bit_grayscale_scan_is_not_blown_out(client):
    """Flatbed scanners often write 16-bit greyscale; it must be scaled, not clipped to white."""
    g16 = skdata.camera().astype(np.uint16) * 257
    r = upload(client, cv2.imencode(".png", g16)[1].tobytes(), "scan16.png")
    assert r.status_code == 201
    p = r.get_json()
    assert p["info"]["mode"].startswith("I;16") and p["info"]["is_monochrome"]
    orig = decode(client.get(f"/api/projects/{p['id']}/images/original"))
    assert abs(float(orig.mean()) - float(skdata.camera().mean())) < 1.0


def test_transparency_is_flattened_on_white(client):
    a = np.dstack([RGB, np.full(RGB.shape[:2], 255, np.uint8)])
    a[:, :256, 3] = 0
    p = upload(client, pil_bytes(Image.fromarray(a), "PNG"), "cutout.png").get_json()
    orig = decode(client.get(f"/api/projects/{p['id']}/images/original"))
    assert orig[:, :256].min() == 255                     # transparent half is white, not hidden pixels


@pytest.mark.parametrize("name,make,mode", [
    ("cmyk.jpg", lambda: pil_bytes(Image.fromarray(RGB).convert("CMYK"), "JPEG"), "CMYK"),
    ("palette.png", lambda: pil_bytes(Image.fromarray(RGB).convert("P"), "PNG"), "P"),
    ("gray.jpg", lambda: pil_bytes(Image.fromarray(RGB).convert("L"), "JPEG"), "L"),
    ("photo.webp", lambda: pil_bytes(Image.fromarray(RGB), "WEBP"), "RGB"),
    ("photo.bmp", lambda: pil_bytes(Image.fromarray(RGB), "BMP"), "RGB"),
    ("scan16.tif", lambda: cv2.imencode(".tiff", ASTRONAUT.astype(np.uint16) * 257)[1].tobytes(), None),
    ("really_a_png.jpg", lambda: pil_bytes(Image.fromarray(RGB), "PNG"), "RGB"),
])
def test_other_formats_accepted(client, name, make, mode):
    r = upload(client, make(), name)
    assert r.status_code == 201, r.get_json()
    info = r.get_json()["info"]
    assert (info["width"], info["height"]) == (512, 512)
    if mode:
        assert info["mode"] == mode


def test_exif_rotation_applied(client):
    ex = Image.Exif()
    ex[0x0112] = 6                                         # "rotate 90° clockwise when displaying"
    raw = pil_bytes(Image.fromarray(skdata.coffee()), "JPEG", exif=ex)    # stored 600x400 landscape
    info = upload(client, raw, "phone.jpg").get_json()["info"]
    assert (info["width"], info["height"]) == (400, 600)   # shown upright as portrait


@pytest.mark.parametrize("data,name,msg", [
    (lambda: pil_bytes(Image.fromarray(RGB), "JPEG")[:20000], "cut.jpg", "incomplete"),
    (lambda: pil_bytes(Image.fromarray(RGB), "GIF"), "anim.gif", "Unsupported file type"),
    (lambda: b"%PDF-1.7 fake", "scan.pdf", "Unsupported file type"),
    (lambda: b"MZ\x90\x00 not an image", "photo.jpg", "not a readable image"),
    (lambda: png(ASTRONAUT), "noextension", "Unsupported file type"),
])
def test_bad_files_rejected_with_clear_message(client, data, name, msg):
    r = upload(client, data(), name)
    assert r.status_code == 400 and msg in r.get_json()["error"], r.get_json()


def test_filename_is_sanitised(client):
    p = upload(client, png(COFFEE), "../../etc/Größmutter 1920 (scan).png").get_json()
    assert p["filename"] == "Größmutter 1920 (scan).png"
    d = client.get(f"/api/projects/{p['id']}/images/original?download=1")
    assert d.status_code == 200 and "/" not in d.headers["Content-Disposition"].split("filename")[-1]


# ------------------------------------------------------------------ sizes
def test_over_pixel_limit_rejected(client):
    """Pillow only refuses images above 2x its limit; we must enforce our own 50 MP cap."""
    big = Image.new("L", (9000, 6000), 128)                # 54 MP, under the 10 000 px side limit
    r = upload(client, pil_bytes(big, "JPEG", quality=50), "huge.jpg")
    assert r.status_code == 400 and "megapixels" in r.get_json()["error"], r.get_json()


def test_side_limit_rejected(client):
    r = upload(client, pil_bytes(Image.new("L", (10001, 100), 128), "PNG"), "strip.png")
    assert r.status_code == 400 and "too large" in r.get_json()["error"]


def test_upload_size_limit(client):
    noise = np.random.default_rng(0).integers(0, 256, (3000, 3000, 3), np.uint8)
    raw = cv2.imencode(".png", noise)[1].tobytes()          # ~27 MB of incompressible data
    assert len(raw) > 25 * 1024 * 1024
    r = upload(client, raw, "noise.png")
    assert r.status_code in (400, 413) and "25 MB" in r.get_json()["error"]


def test_large_photo_processed_at_work_resolution(client):
    big = cv2.resize(DAMAGED_PORTRAIT, (6000, 6000), interpolation=cv2.INTER_CUBIC)   # 36 MP
    p = upload(client, jpg(big, 85), "big_scan.jpg").get_json()
    t0 = time.time()
    m = restore(client, p["id"])
    assert m["status"] == "done" and m["failed_steps"] == [], m
    assert any("processed at 2048x2048" in w for w in m["warnings"])
    assert (m["result"]["width"], m["result"]["height"]) == (4096, 4096)      # capped at OUTPUT_MAX_SIDE
    print(f"\n36 MP restoration: {time.time() - t0:.1f} s")


@pytest.mark.parametrize("w,h", [(64, 64), (3000, 64), (64, 1500)])
def test_tiny_and_extreme_aspect_ratios(client, w, h):
    img = cv2.resize(DAMAGED_PORTRAIT, (w, h), interpolation=cv2.INTER_AREA)
    p = upload(client, png(img), f"odd_{w}x{h}.png").get_json()
    m = restore(client, p["id"])
    assert m["status"] == "done", m
    assert m["failed_steps"] == [], [(s["key"], s["detail"]) for s in m["steps"] if s["status"] == "failed"]
    out = decode(client.get(f"/api/projects/{p['id']}/images/result"))
    oh, ow = out.shape[:2]
    assert max(oh, ow) == min(2 * max(w, h), 4096)          # 2x, capped at OUTPUT_MAX_SIDE
    assert abs(ow / oh - w / h) / (w / h) < 0.03            # aspect ratio preserved


# ------------------------------------------------------------------ masks
def test_mask_of_different_size_is_scaled(client):
    p = upload(client, png(ASTRONAUT), "m.png").get_json()
    small_mask = np.zeros((128, 128), np.uint8)
    cv2.circle(small_mask, (64, 64), 10, 255, -1)
    r = client.post(f"/api/projects/{p['id']}/restore",
                    data={"options": json.dumps({"auto_detect": False, "enhance": False, "faces": False}),
                          "mask": (io.BytesIO(png(small_mask)), "mask.png")}, content_type="multipart/form-data")
    assert r.status_code == 202
    m = wait_done(client, p["id"])
    assert step(m, "inpaint")["status"] == "done"
    mask = decode(client.get(f"/api/projects/{p['id']}/images/mask"))
    assert mask.shape[:2] == (512, 512) and mask[256, 256].max() == 255


def test_mask_that_is_not_an_image(client):
    p = upload(client, png(ASTRONAUT), "m2.png").get_json()
    r = client.post(f"/api/projects/{p['id']}/restore", data={"mask": (io.BytesIO(b"nope"), "mask.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and "Invalid mask" in r.get_json()["error"]


# ------------------------------------------------------------------ load & robustness
def test_many_jobs_queue_and_all_finish(client):
    ids = [upload(client, jpg(DAMAGED_PORTRAIT), f"batch{i}.jpg").get_json()["id"] for i in range(4)]
    statuses = [client.post(f"/api/projects/{i}/restore", json={"colorize": i == ids[0]}).status_code for i in ids]
    assert statuses == [202] * 4
    queued = [client.get(f"/api/projects/{i}").get_json()["status"] for i in ids]
    assert queued.count("processing") <= 1                 # one at a time on the GPU
    results = [wait_done(client, i) for i in ids]
    assert all(r["status"] == "done" for r in results)
    health = client.get("/api/health").get_json()
    assert health["queue"] == 0


def test_interrupted_jobs_marked_failed_after_restart(client):
    from utils import storage
    p = upload(client, png(COFFEE), "interrupted.png").get_json()
    storage.update_meta(p["id"], status="processing")      # as if the server died mid-job
    storage.recover_interrupted()
    m = client.get(f"/api/projects/{p['id']}").get_json()
    assert m["status"] == "failed" and "retry" in m["error"]
    assert restore(client, p["id"])["status"] == "done"    # and it can be retried


def test_cpu_only_inference(client):
    """Machines without a GPU must work too (slower, with the light enhancer)."""
    from models.registry import Registry
    from pipelines import restore as pipeline
    reg = Registry()
    reg.device = torch.device("cpu")
    p = upload(client, jpg(DAMAGED_PORTRAIT), "cpu.jpg").get_json()
    t0 = time.time()
    m = pipeline.run(p["id"], pipeline.Options(colorize=True), reg)
    assert m["status"] == "done" and m["failed_steps"] == [], m
    assert m["result"]["device"] == "cpu"
    assert "realesr-general-x4v3" in step(m, "enhance")["detail"]
    print(f"\nCPU-only restoration of 512 px photo: {time.time() - t0:.1f} s")


# ------------------------------------------------------------------ regressions found on real photos
def test_tiles_have_no_seams():
    """Blended tiling must match a single untiled pass closely, with no step at tile borders."""
    import torch.nn.functional as F
    from utils.image_io import run_tiled
    x = torch.rand(1, 3, 700, 900)
    fn = lambda t: F.interpolate(F.avg_pool2d(t, 5, 1, 2), scale_factor=2, mode="nearest")
    tiled, full = run_tiled(fn, x, 2, tile=256, overlap=64), fn(x)
    assert tiled.shape == full.shape
    border = (slice(None), slice(None), slice(20, -20), slice(20, -20))   # reflect padding differs at image edge
    assert (tiled - full)[border].abs().max() < 0.02


def test_tone_keeps_colour_balance():
    from utils import tone
    faded = (COFFEE.astype(np.float32) * 0.6 + 60).astype(np.uint8)
    out = tone.correct(faded, monochrome=False)
    def hue(img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        return np.degrees(np.arctan2(lab[..., 2].mean() - 128, lab[..., 1].mean() - 128))
    assert abs(hue(out) - hue(COFFEE)) < 5                    # average hue of the clean photo is kept
    assert np.percentile(out, 99) - np.percentile(out, 1) > np.percentile(faded, 99) - np.percentile(faded, 1)


def test_noisy_sepia_is_monochrome():
    """Grain adds random colour to single pixels; a noisy sepia print must still count as black-and-white."""
    from utils.image_io import is_monochrome
    from utils.synthetic_damage import degrade
    for seed in range(5):
        assert is_monochrome(degrade(COFFEE, seed=seed, tear=True, noise_sigma=12).image)
    assert not is_monochrome(COFFEE) and not is_monochrome(ASTRONAUT)
