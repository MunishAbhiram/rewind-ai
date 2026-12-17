"""Phase 1 feasibility: load every pretrained checkpoint and run it on real inputs.

Each test is independent: a failure is recorded and the next test still runs.
Ground truth comes from clean public-domain test images (scikit-image's bundled
NASA 'astronaut' and 'coffee'), degraded with backend/utils/synthetic_damage.py,
so every metric below is measured, not estimated.

    cd rewind-ai/backend && .venv/bin/python ../feasibility/test_models.py [--device mps|cpu]
"""
import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage import data as skdata
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from models.scratch_detector_arch import ScratchUNet  # noqa: E402
from utils.synthetic_damage import degrade  # noqa: E402

W = ROOT / "backend" / "weights"
OUT = ROOT / "feasibility" / "results"
OUT.mkdir(parents=True, exist_ok=True)

import spandrel  # noqa: E402
import spandrel_extra_arches  # noqa: E402

spandrel_extra_arches.install()
_lpips = None


def lp(a, b):
    """LPIPS (AlexNet) between two BGR uint8 images; lower is better."""
    global _lpips
    import lpips
    if _lpips is None:
        _lpips = lpips.LPIPS(net="alex", verbose=False)
    t = lambda x: torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.no_grad():
        return float(_lpips(t(a), t(b)))


def metrics(pred, gt):
    return {"psnr": round(float(psnr(gt, pred, data_range=255)), 2),
            "ssim": round(float(ssim(gt, pred, channel_axis=2, data_range=255)), 4),
            "lpips": round(lp(pred, gt), 4)}


def to_t(bgr, dev):
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(dev)


def to_img(t):
    a = t.detach().squeeze(0).clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
    return cv2.cvtColor((a * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def timed(fn, dev, warmup=True):
    if warmup:
        fn()
        sync(dev)
    t0 = time.perf_counter()
    r = fn()
    sync(dev)
    return r, round(time.perf_counter() - t0, 3)


def save(name, img):
    cv2.imwrite(str(OUT / name), img)


# ---------------------------------------------------------------- test inputs
astronaut = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)          # 512x512, one face
coffee = cv2.cvtColor(skdata.coffee(), cv2.COLOR_RGB2BGR)                # 400x600, no face
dmg = degrade(astronaut, seed=7, scratches=7, dust=150, tear=False)
save("input_astronaut_clean.png", astronaut)
save("input_astronaut_damaged.png", dmg.image)
save("input_astronaut_damage_mask_gt.png", dmg.mask)


# ---------------------------------------------------------------- tests
def t_scratch(dev):
    sd = torch.load(W / "bopbtl_scratch_detector.pt", map_location="cpu", weights_only=False)["model_state"]
    net = ScratchUNet()
    net.load_state_dict(sd, strict=True)
    net.to(dev).eval()
    gray = cv2.cvtColor(dmg.image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    res = {}
    # official default resizes the short side to 256; we also test full resolution
    for mode, (th, tw) in {"scale_256": (256, 256), "full_size": (h, w)}.items():
        th, tw = int(round(th / 16) * 16), int(round(tw / 16) * 16)
        x = torch.from_numpy(cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)).float().div(255)
        x = ((x - 0.5) / 0.5)[None, None].to(dev)
        with torch.no_grad():
            p, dt = timed(lambda: torch.sigmoid(net(x)), dev)
        p = cv2.resize(p[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
        best = None
        for thr in (0.2, 0.3, 0.4, 0.5):
            pred = p >= thr
            gt = dmg.mask > 0
            inter, union = (pred & gt).sum(), (pred | gt).sum()
            prec = inter / max(pred.sum(), 1)
            rec = inter / max(gt.sum(), 1)
            r = {"thr": thr, "iou": round(float(inter / max(union, 1)), 4), "precision": round(float(prec), 4),
                 "recall": round(float(rec), 4)}
            if thr == 0.4:
                res[mode] = {"official_thr_0.4": r, "seconds": dt}
                save(f"scratch_mask_{mode}.png", (pred * 255).astype(np.uint8))
            if best is None or r["iou"] > best["iou"]:
                best = r
        res[mode]["best_threshold"] = best
    # false-positive check on an undamaged photo
    g2 = cv2.cvtColor(coffee, cv2.COLOR_BGR2GRAY)
    x = ((torch.from_numpy(cv2.resize(g2, (384, 256))).float().div(255) - 0.5) / 0.5)[None, None].to(dev)
    with torch.no_grad():
        fp = float((torch.sigmoid(net(x)) >= 0.4).float().mean())
    res["clean_photo_flagged_fraction"] = round(fp, 5)
    res["params_M"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    return res


def t_lama(dev):
    m = spandrel.ModelLoader(device="cpu").load_from_file(W / "big-lama.pth").to(dev).eval()
    mask = cv2.dilate(dmg.mask, np.ones((5, 5), np.uint8))  # pad mask, as in LaMa's own refinement advice
    img_t, mask_t = to_t(dmg.image, dev), torch.from_numpy(mask).float().div(255)[None, None].to(dev)
    out, dt = timed(lambda: m(img_t, mask_t), dev)
    out = to_img(out)
    telea = cv2.inpaint(dmg.image, mask, 3, cv2.INPAINT_TELEA)
    save("lama_inpainted.png", out)
    save("baseline_opencv_telea.png", telea)
    return {"arch": m.architecture.name, "params_M": round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2),
            "seconds_512px": dt,
            "vs_clean_aged": {"damaged_input": metrics(dmg.image, dmg.clean_gray),
                              "opencv_telea_baseline": metrics(telea, dmg.clean_gray),
                              "lama": metrics(out, dmg.clean_gray)}}


def _face_helper(dev, upscale=1):
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    return FaceRestoreHelper(upscale, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                             save_ext="png", use_parse=True, device=dev, model_rootpath=str(W))


def t_gfpgan(dev):
    m = spandrel.ModelLoader(device="cpu").load_from_file(W / "GFPGANv1.4.pth").to(dev).eval()
    # degrade: x4 down, blur, noise, JPEG, back up (classic blind-face-restoration input)
    lq = cv2.resize(astronaut, (128, 128), interpolation=cv2.INTER_AREA)
    lq = cv2.GaussianBlur(lq, (0, 0), 1.2)
    lq = np.clip(lq + np.random.default_rng(1).normal(0, 5, lq.shape), 0, 255).astype(np.uint8)
    lq = cv2.imdecode(cv2.imencode(".jpg", lq, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1)
    lq = cv2.resize(lq, (512, 512), interpolation=cv2.INTER_CUBIC)
    save("gfpgan_input_lq.png", lq)
    helper = _face_helper(dev)

    def run():
        helper.clean_all()
        helper.read_image(lq)
        n = helper.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
        helper.align_warp_face()
        for face in helper.cropped_faces:
            x = to_t(face, dev) * 2 - 1                       # GFPGAN expects [-1, 1]
            with torch.no_grad():
                y = m.model(x, return_rgb=False)[0]
            helper.add_restored_face(to_img((y + 1) / 2))
        helper.get_inverse_affine(None)
        return n, helper.paste_faces_to_input_image(upsample_img=lq)

    (n, out), dt = timed(run, dev)
    save("gfpgan_restored.png", out)
    # face-only crop metrics (the region GFPGAN changes)
    x0, y0, x1, y1 = [int(v) for v in helper.det_faces[0][:4]]
    crop = lambda im: im[max(y0, 0):y1, max(x0, 0):x1]
    helper.clean_all()
    helper.read_image(coffee)
    n_coffee = helper.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
    return {"faces_detected": n, "faces_detected_on_no_face_photo": n_coffee, "seconds_512px": dt,
            "face_region_vs_gt": {"degraded_input": metrics(crop(lq), crop(astronaut)),
                                  "gfpgan": metrics(crop(out), crop(astronaut))}}


def t_esrgan(dev):
    lr = cv2.resize(astronaut, (256, 256), interpolation=cv2.INTER_AREA)
    bic = cv2.resize(lr, (512, 512), interpolation=cv2.INTER_CUBIC)
    res = {"bicubic_baseline_x2": metrics(bic, astronaut)}
    for name, f in [("RealESRGAN_x2plus", "RealESRGAN_x2plus.pth"),
                    ("realesr-general-x4v3", "realesr-general-x4v3.pth")]:
        m = spandrel.ModelLoader(device="cpu").load_from_file(W / f).to(dev).eval()
        out, dt = timed(lambda: m(to_t(lr, dev)), dev)
        out = to_img(out)
        if out.shape[0] != 512:
            out = cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA)
        save(f"sr_{name}.png", out)
        res[name] = {"arch": m.architecture.name, "scale": m.scale, "seconds_256_to_out": dt,
                     **metrics(out, astronaut)}
    # throughput at a realistic photo size (1024 px long side) with the x2 model
    m = spandrel.ModelLoader(device="cpu").load_from_file(W / "RealESRGAN_x2plus.pth").to(dev).eval()
    big = cv2.resize(coffee, (1024, 683))
    _, dt = timed(lambda: m(to_t(big, dev)), dev, warmup=False)
    res["RealESRGAN_x2plus_1024px_seconds"] = dt
    return res


def load_ddcolor(path, dev):
    m = spandrel.ModelLoader(device="cpu").load_from_file(path)
    m.model.input_size = (512, 512)  # official config.json for every released DDColor checkpoint
    return m.to(dev).eval()


def gray_t(bgr, dev):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return torch.from_numpy(g).float().div(255)[None, None].to(dev)


def t_ddcolor(dev):
    gray = cv2.cvtColor(cv2.cvtColor(astronaut, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    save("ddcolor_input_gray.png", gray)
    res = {"grayscale_baseline": metrics(gray, astronaut)}
    for name in ("ddcolor_paper_tiny", "ddcolor_modelscope"):
        m = load_ddcolor(W / f"{name}.pth", dev)
        out, dt = timed(lambda: m(gray_t(gray, dev)), dev)
        out = to_img(out)
        save(f"color_{name}.png", out)
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        res[name] = {"params_M": round(sum(p.numel() for p in m.model.parameters()) / 1e6, 1), "seconds": dt,
                     "mean_saturation": round(float(hsv[..., 1].mean()), 1), **metrics(out, astronaut)}
    res["note"] = "Colorization is one-to-many: PSNR vs the original colours is a weak proxy; judge visually too."
    return res


def t_pipeline_damaged(dev):
    """Chain detector-free path on the damaged image: inpaint(gt mask) -> face -> x2 -> colour, to check
    the models compose without shape/dtype/device issues."""
    lama = spandrel.ModelLoader(device="cpu").load_from_file(W / "big-lama.pth").to(dev).eval()
    sr = spandrel.ModelLoader(device="cpu").load_from_file(W / "RealESRGAN_x2plus.pth").to(dev).eval()
    col = load_ddcolor(W / "ddcolor_paper_tiny.pth", dev)
    t0 = time.perf_counter()
    mask = cv2.dilate(dmg.mask, np.ones((5, 5), np.uint8))
    x = to_img(lama(to_t(dmg.image, dev), torch.from_numpy(mask).float().div(255)[None, None].to(dev)))
    x = to_img(sr(to_t(x, dev)))
    x = to_img(col(gray_t(x, dev)))
    sync(dev)
    save("pipeline_inpaint_sr_color.png", x)
    return {"seconds_total": round(time.perf_counter() - t0, 2), "output_shape": list(x.shape)}


TESTS = {"scratch_detection_bopbtl": t_scratch, "inpainting_lama": t_lama, "face_gfpgan_v1.4": t_gfpgan,
         "upscale_realesrgan": t_esrgan, "colorization_ddcolor": t_ddcolor, "chain_smoke_test": t_pipeline_damaged}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    report = {"env": {"python": platform.python_version(), "torch": torch.__version__,
                      "spandrel": spandrel.__version__, "machine": platform.machine(),
                      "device": a.device}, "tests": {}}
    for name, fn in TESTS.items():
        if a.only and name not in a.only:
            continue
        print(f"--- {name} on {a.device}", flush=True)
        try:
            r = fn(torch.device(a.device))
            report["tests"][name] = {"status": "ok", **r}
        except Exception as e:  # record and continue
            traceback.print_exc()
            report["tests"][name] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(report["tests"][name], indent=1), flush=True)
    (OUT / f"report_{a.device}{'_partial' if a.only else ''}.json").write_text(json.dumps(report, indent=2))
