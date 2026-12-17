"""Phase 5 evaluation: measured quality of every Rewind AI stage against classical baselines.

Method: take clean photos (DIV2K validation 0801-0850), damage them with the synthetic damage
generator (fixed seed per image, so runs are repeatable), restore them, and compare with the
undamaged original. The damage generator is the same one the detector fine-tune trains on, but
the training uses DIV2K *train* images (0001-0800), so these 50 photos are never seen in training.

    cd rewind-ai/backend
    .venv/bin/python ../evaluation/evaluate.py                         # all four tests
    .venv/bin/python ../evaluation/evaluate.py --only detect --detector weights/damage_detector_finetuned.pth

Outputs go to evaluation/results/ (JSON with every per-image number, a Markdown summary, sample sheets).
"""
import argparse
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
_tmp = tempfile.mkdtemp(prefix="rewind_eval_")
os.environ["REWIND_UPLOADS_DIR"] = f"{_tmp}/uploads"
os.environ["REWIND_OUTPUTS_DIR"] = f"{_tmp}/outputs"

import lpips  # noqa: E402
import torch  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio, structural_similarity  # noqa: E402

from models.damage_detector import DamageDetector  # noqa: E402
from models.registry import Registry  # noqa: E402
from utils import tone  # noqa: E402
from utils.synthetic_damage import degrade  # noqa: E402

DATA = ROOT / "data" / "div2k_valid50"
OUT = ROOT / "evaluation" / "results"
SIZE = 512


# ------------------------------------------------------------------ data & metrics
def load_images(limit):
    files = sorted(DATA.glob("*.png"))[:limit]
    if not files:
        raise SystemExit(f"No images in {DATA}. See evaluation/README.md for the download.")
    out = []
    for f in files:
        img = cv2.imread(str(f))
        s = SIZE / min(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        y, x = (img.shape[0] - SIZE) // 2, (img.shape[1] - SIZE) // 2
        out.append((f.stem, img[y:y + SIZE, x:x + SIZE].copy()))
    return out


def gray3(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class Metrics:
    def __init__(self, device):
        self.device = device
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.inference_mode()
    def __call__(self, out, ref, region=None):
        if out.shape != ref.shape:
            out = cv2.resize(out, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        t = lambda im: torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() \
            .div(127.5).sub(1).to(self.device)
        r = {
            "psnr": float(peak_signal_noise_ratio(ref, out, data_range=255)),
            "ssim": float(structural_similarity(ref, out, channel_axis=2, data_range=255)),
            "lpips": float(self.lp(t(out), t(ref)).item()),
        }
        # PSNR after a least-squares gain/offset match of brightness to the reference: separates
        # "details restored" from "exact exposure guessed" (fading destroys the original levels).
        o, rf = out.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
        a, b = np.polyfit(o, rf, 1)
        aligned = np.clip(a * out.astype(np.float64) + b, 0, 255)
        r["psnr_aligned"] = float(peak_signal_noise_ratio(ref.astype(np.float64), aligned, data_range=255))
        if region is not None and region.any():      # PSNR inside the damaged area only
            mse = np.mean((out[region > 0].astype(np.float64) - ref[region > 0]) ** 2)
            r["psnr_masked"] = float(10 * np.log10(255 ** 2 / max(mse, 1e-10)))
        return r


def mask_scores(pred, gt):
    p, g = pred > 0, gt > 0
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    return {"tp": tp, "fp": fp, "fn": fn,
            "iou": tp / max(tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}


def summarise_masks(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "iou_pooled": tp / max(tp + fp + fn, 1), "iou_mean": float(np.mean([r["iou"] for r in rows])),
            "n": len(rows)}


def mean_std(rows, key):
    v = [r[key] for r in rows if key in r]
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}


# ------------------------------------------------------------------ classical baselines
def classical_detect(bgr):
    """Morphological top-hat: thin bright or dark structures that differ from their surroundings."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bright = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
    dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)
    return (((bright > 45) | (dark > 45)) * 255).astype(np.uint8)


def classical_restore(bgr):
    mask = cv2.dilate(classical_detect(bgr), np.ones((3, 3), np.uint8))
    out = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
    out = cv2.fastNlMeansDenoisingColored(out, None, 7, 7, 7, 21)
    return tone.correct(out, monochrome=True)


# ------------------------------------------------------------------ tests
DAMAGE_TYPES = {
    "scratches": dict(scratches=6, dust=0, tear=False),
    "dust": dict(scratches=0, dust=120, tear=False),
    "tear": dict(scratches=0, dust=0, tear=True),
    "all": dict(scratches=6, dust=120, tear=True),
}


def test_detect(images, device, detector_paths):
    detectors = {name: DamageDetector(device, weights=Path(p)) for name, p in detector_paths.items()}
    detectors["classical (top-hat)"] = classical_detect
    rows = {d: {t: [] for t in DAMAGE_TYPES} for d in detectors}
    for i, (_, clean) in enumerate(images):
        for t, kw in DAMAGE_TYPES.items():
            dg = degrade(clean, seed=1000 + i, **kw)
            for dname, det in detectors.items():
                rows[dname][t].append(mask_scores(det(dg.image), dg.mask))
    return {d: {t: summarise_masks(r) for t, r in per.items()} for d, per in rows.items()}


def test_inpaint(images, reg, metrics):
    lama = reg.get("inpainter")
    methods = {
        "Big-LaMa": lambda im, m: lama(im, m),
        "OpenCV Telea": lambda im, m: cv2.inpaint(im, cv2.dilate(m, np.ones((5, 5), np.uint8)), 3, cv2.INPAINT_TELEA),
        "OpenCV Navier-Stokes": lambda im, m: cv2.inpaint(im, cv2.dilate(m, np.ones((5, 5), np.uint8)), 3, cv2.INPAINT_NS),
        "no inpainting": lambda im, m: im,
    }
    rows = {k: [] for k in methods}
    times = {k: 0.0 for k in methods}
    for i, (_, clean) in enumerate(images):
        dg = degrade(clean, seed=2000 + i, **DAMAGE_TYPES["all"], fade=0, noise_sigma=0, blur=0)
        ref = dg.clean_gray                      # the same photo just before the damage was added
        for k, fn in methods.items():
            t0 = time.perf_counter()
            out = fn(dg.image, dg.mask)
            times[k] += time.perf_counter() - t0
            rows[k].append(metrics(out, ref, region=dg.mask))
    return {k: {m: mean_std(r, m) for m in ("psnr", "psnr_masked", "ssim", "lpips")} |
            {"seconds_per_image": times[k] / len(images)} for k, r in rows.items()}, None


def test_end_to_end(images, metrics, samples):
    from app import create_app
    client = create_app(start_background=False).test_client()

    def restore(png_bytes, options):
        p = client.post("/api/projects", data={"image": (io.BytesIO(png_bytes), "eval.png")},
                        content_type="multipart/form-data").get_json()
        client.post(f"/api/projects/{p['id']}/restore", json=options)
        while (m := client.get(f"/api/projects/{p['id']}").get_json())["status"] not in ("done", "failed"):
            time.sleep(0.05)
        if m["failed_steps"]:
            raise RuntimeError(f"failed steps {m['failed_steps']}")
        b = client.get(f"/api/projects/{p['id']}/images/result").data
        client.delete(f"/api/projects/{p['id']}")
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), m["result"]["seconds"]

    base = {"upscale": 1, "colorize": False}
    variants = {
        "Rewind AI (full)": base,
        "  without damage repair": base | {"auto_detect": False, "inpaint": False},
        "  without tone correction": base | {"tone": False},
        "  without face restoration": base | {"faces": False},
        "  without enhancement": base | {"enhance": False},
    }
    rows = {k: [] for k in ["damaged input (no processing)", "classical pipeline"] + list(variants)}
    secs = {k: [] for k in variants}
    for i, (name, clean) in enumerate(images):
        dg = degrade(clean, seed=3000 + i, **DAMAGE_TYPES["all"])
        ref = gray3(clean)                       # target: the original, undamaged, unfaded photo in B&W
        png = cv2.imencode(".png", dg.image)[1].tobytes()
        outs = {"damaged input (no processing)": dg.image, "classical pipeline": classical_restore(dg.image)}
        for k, opts in variants.items():
            outs[k], s = restore(png, opts)
            secs[k].append(s)
        for k, o in outs.items():
            rows[k].append(metrics(gray3(o), ref))
        if i < samples:
            sheet = [ref, dg.image, outs["classical pipeline"], outs["Rewind AI (full)"]]
            cv2.imwrite(str(OUT / f"sample_{name}.jpg"), label_row(sheet,
                        ["original", "damaged input", "classical", "Rewind AI"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"  e2e {i + 1}/{len(images)}", end="\r", flush=True)
    res = {k: {m: mean_std(r, m) for m in ("psnr", "psnr_aligned", "ssim", "lpips")} for k, r in rows.items()}
    for k in variants:
        res[k]["seconds_per_image"] = float(np.mean(secs[k]))
    return res


def test_colorize(images, reg, metrics):
    models = {"DDColor tiny (fast)": reg.get("colorizer_fast"),
              "grayscale (no colour)": lambda im: im}
    if reg.available("colorizer_quality"):
        models["DDColor large (quality)"] = reg.get("colorizer_quality")

    def colourfulness(bgr):                       # Hasler & Süsstrunk (2003)
        b, g, r = [c.astype(np.float64) for c in cv2.split(bgr)]
        rg, yb = r - g, 0.5 * (r + g) - b
        return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))

    rows = {k: [] for k in models}
    gt_c = []
    for _, clean in images:
        g = gray3(clean)
        gt_c.append(colourfulness(clean))
        for k, fn in models.items():
            out = fn(g)
            rows[k].append(metrics(out, clean) | {"colourfulness": colourfulness(out)})
    res = {k: {m: mean_std(r, m) for m in ("psnr", "ssim", "lpips", "colourfulness")} for k, r in rows.items()}
    res["ground truth"] = {"colourfulness": {"mean": float(np.mean(gt_c)), "std": float(np.std(gt_c)), "n": len(gt_c)}}
    return res


def label_row(imgs, labels):
    cells = []
    for im, lab in zip(imgs, labels):
        c = cv2.copyMakeBorder(im, 30, 0, 0, 6, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(c, lab, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 230), 1, cv2.LINE_AA)
        cells.append(c)
    return np.hstack(cells)


# ------------------------------------------------------------------ report
def fmt(d, key, digits=2):
    return f"{d[key]['mean']:.{digits}f} ± {d[key]['std']:.{digits}f}" if key in d else "–"


def markdown(results, meta):
    L = [f"# Evaluation results\n\n{meta['images']} DIV2K validation photos ({meta['first']}–{meta['last']}), "
         f"centre-cropped to {SIZE}×{SIZE}, device `{meta['device']}`, run {meta['date']}. "
         "Mean ± standard deviation over images. PSNR/SSIM: higher is better. LPIPS: lower is better.\n"]
    if "detect" in results:
        L.append("## 1. Damage detection (pixel level, pooled over all images)\n")
        L.append("| Detector | Damage | Precision | Recall | F1 | IoU |\n|---|---|---|---|---|---|")
        for d, per in results["detect"].items():
            for t, s in per.items():
                L.append(f"| {d} | {t} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['iou_pooled']:.3f} |")
        L.append("")
    if "inpaint" in results:
        L.append("## 2. Inpainting with the true damage mask\n")
        L.append("| Method | PSNR | PSNR in damaged area | SSIM | LPIPS | s / image |\n|---|---|---|---|---|---|")
        for k, s in results["inpaint"].items():
            L.append(f"| {k} | {fmt(s, 'psnr')} | {fmt(s, 'psnr_masked')} | {fmt(s, 'ssim', 3)} | {fmt(s, 'lpips', 3)} "
                     f"| {s['seconds_per_image']:.3f} |")
        L.append("")
    if "e2e" in results:
        L.append("## 3. Full restoration (damaged, faded, noisy, blurred → original B&W)\n")
        L.append("| Method | PSNR | PSNR (brightness-matched) | SSIM | LPIPS | s / image |\n|---|---|---|---|---|---|")
        for k, s in results["e2e"].items():
            t = f"{s['seconds_per_image']:.2f}" if "seconds_per_image" in s else "–"
            L.append(f"| {k} | {fmt(s, 'psnr')} | {fmt(s, 'psnr_aligned')} | {fmt(s, 'ssim', 3)} | {fmt(s, 'lpips', 3)} | {t} |")
        L.append("")
    if "colorize" in results:
        L.append("## 4. Colorization (grayscale → original colours)\n")
        L.append("| Method | PSNR | SSIM | LPIPS | Colourfulness |\n|---|---|---|---|---|")
        for k, s in results["colorize"].items():
            L.append(f"| {k} | {fmt(s, 'psnr')} | {fmt(s, 'ssim', 3)} | {fmt(s, 'lpips', 3)} | {fmt(s, 'colourfulness', 1)} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["detect", "inpaint", "e2e", "colorize"], action="append")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--detector", action="append", default=[],
                    help="extra detector checkpoint to compare (path, relative to backend/)")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tests = args.only or ["detect", "inpaint", "e2e", "colorize"]

    reg = Registry()
    images = load_images(args.limit)
    metrics = Metrics(reg.device)
    meta = {"images": len(images), "first": images[0][0], "last": images[-1][0], "device": str(reg.device),
            "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__}
    print(f"{len(images)} images, device {reg.device}")
    results = {}
    t0 = time.time()
    if "detect" in tests:
        paths = {"pretrained (Microsoft BOPBTL)": BACKEND / "weights" / "bopbtl_scratch_detector.pt"}
        for p in args.detector:
            paths[f"fine-tuned ({Path(p).name})"] = (BACKEND / p) if not Path(p).is_absolute() else Path(p)
        results["detect"] = test_detect(images, reg.device, paths)
        print(f"detect done ({time.time() - t0:.0f}s)")
    if "inpaint" in tests:
        results["inpaint"], _ = test_inpaint(images, reg, metrics)
        print(f"inpaint done ({time.time() - t0:.0f}s)")
    if "e2e" in tests:
        results["e2e"] = test_end_to_end(images, metrics, args.samples)
        print(f"e2e done ({time.time() - t0:.0f}s)")
    if "colorize" in tests:
        results["colorize"] = test_colorize(images, reg, metrics)
        print(f"colorize done ({time.time() - t0:.0f}s)")

    suffix = "" if set(tests) == {"detect", "inpaint", "e2e", "colorize"} and not args.detector else \
        "_" + "_".join(tests) + ("_finetuned" if args.detector else "")
    (OUT / f"results{suffix}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    (OUT / f"results{suffix}.md").write_text(markdown(results, meta))
    print(markdown(results, meta))


if __name__ == "__main__":
    main()
