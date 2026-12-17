"""Fine-tune the damage detector on this machine (Apple MPS, CUDA or CPU).

Same data, damage, loss and schedule as notebooks/finetune_damage_detector.ipynb (the Colab version);
it imports the app's own synthetic_damage.py and ScratchUNet, so training and the app cannot drift apart.

    cd rewind-ai/backend
    .venv/bin/python ../notebooks/finetune_local.py prepare --zip ../data/div2k_train_dl/DIV2K_train_HR.zip
    .venv/bin/python ../notebooks/finetune_local.py train            # 2000 steps, ~80 min on an Apple M5

Output: backend/weights/damage_detector_finetuned.pth (best validation F1) and
        evaluation/results/finetune_history.json
"""
import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from models.scratch_detector_arch import ScratchUNet  # noqa: E402
from utils.synthetic_damage import degrade  # noqa: E402

DATA = ROOT / "data" / "div2k_train_1024"
PRE = ROOT / "backend/weights/bopbtl_scratch_detector.pt"
OUT = ROOT / "backend/weights/damage_detector_finetuned.pth"
HIST = ROOT / "evaluation/results/finetune_history.json"
CROP = 256


def _reflect_pad(x, pad):
    """Exactly what nn.ReflectionPad2d computes, built from slicing so its backward pass is fast on Apple MPS
    (the built-in reflection-pad backward stalls there). Used only while training; checked equal below."""
    l, r, t, b = [int(p) for p in pad]
    if l or r:
        x = torch.cat(([x[..., :, 1:l + 1].flip(-1)] if l else []) + [x] + ([x[..., :, -r - 1:-1].flip(-1)] if r else []), -1)
    if t or b:
        x = torch.cat(([x[..., 1:t + 1, :].flip(-2)] if t else []) + [x] + ([x[..., -b - 1:-1, :].flip(-2)] if b else []), -2)
    return x


def use_fast_reflect_pad():
    probe = torch.randn(2, 3, 20, 24)
    for p in ([1, 1, 1, 1], [2, 1, 2, 1], [0, 1, 0, 1], [3, 3, 3, 3]):
        m = torch.nn.ReflectionPad2d(p)
        assert torch.equal(m(probe), _reflect_pad(probe, m.padding)), p
    torch.nn.ReflectionPad2d.forward = lambda self, x: _reflect_pad(x, self.padding)


def prepare(zip_path):
    """Shrink each DIV2K train photo once to a 1024 px long side (the app detects at <= 1024 px)."""
    DATA.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".png"))
        for i, n in enumerate(names):
            out = DATA / Path(n).name
            if out.exists():
                continue
            im = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            s = 1024 / max(im.shape[:2])
            cv2.imwrite(str(out), cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
            if i % 100 == 0:
                print(f"{i}/{len(names)}", flush=True)
    print("prepared", len(list(DATA.glob("*.png"))), "photos in", DATA)


def sample(f, rng):
    im = cv2.imread(f)
    s = rng.uniform(max(0.35, (CROP + 1) / min(im.shape[:2])), 1.0)   # never smaller than the crop
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y = rng.integers(0, im.shape[0] - CROP + 1)
    x = rng.integers(0, im.shape[1] - CROP + 1)
    crop = im[y:y + CROP, x:x + CROP]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    clean_only = rng.random() < 0.125
    dg = degrade(np.ascontiguousarray(crop), seed=int(rng.integers(1 << 31)),
                 scratches=0 if clean_only else int(rng.integers(0, 11)),
                 dust=0 if clean_only else int(rng.integers(0, 201)),
                 tear=(not clean_only) and rng.random() < 0.4,
                 grayscale=rng.random() < 0.85, fade=rng.uniform(0, 0.5),
                 noise_sigma=rng.uniform(0, 10), blur=rng.uniform(0, 1.5))
    g = cv2.cvtColor(dg.image, cv2.COLOR_BGR2GRAY)
    x = (torch.from_numpy(g).float().div(255) - 0.5) / 0.5          # same normalisation as the app
    return x[None], torch.from_numpy(dg.mask > 0).float()[None]


class Synthetic(Dataset):
    def __init__(self, files, n, fixed=False):
        self.files, self.n, self.fixed = files, n, fixed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(i if self.fixed else None)      # validation = same samples every time
        return sample(self.files[i % len(self.files)] if self.fixed else rng.choice(self.files), rng)


def train(iters, batch, accum, lr, workers, eval_every):
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if dev.type == "mps":
        use_fast_reflect_pad()
    amp = dev.type in ("mps", "cuda")       # bfloat16 autocast: about 2x faster, no loss scaling needed
    files = sorted(str(p) for p in DATA.glob("*.png"))
    train_files = [f for f in files if int(Path(f).name[:4]) <= 750]
    val_files = [f for f in files if int(Path(f).name[:4]) > 750]
    print(len(train_files), "train /", len(val_files), "validation photos | device", dev, flush=True)

    val = [Synthetic(val_files, 400, fixed=True)[i] for i in range(400)]
    val_x, val_y = torch.stack([v[0] for v in val]), torch.stack([v[1] for v in val])
    print("validation set:", tuple(val_x.shape), f"{val_y.mean():.2%} damaged pixels", flush=True)

    net = ScratchUNet()
    net.load_state_dict(torch.load(PRE, map_location="cpu", weights_only=True)["model_state"], strict=True)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.05)
    loader = DataLoader(Synthetic(train_files, iters * batch * accum), batch_size=batch, num_workers=workers,
                        persistent_workers=True, prefetch_factor=4)
    pos_weight = torch.tensor(4.0, device=dev)

    def loss_fn(logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        p = torch.sigmoid(logits)
        return bce + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)

    @torch.no_grad()
    def evaluate(threshold=0.4):
        net.eval()
        tp = fp = fn = 0
        for i in range(0, len(val_x), 32):
            p = torch.sigmoid(net(val_x[i:i + 32].to(dev))) >= threshold
            y = val_y[i:i + 32].to(dev) > 0
            tp += (p & y).sum().item(); fp += (p & ~y).sum().item(); fn += (~p & y).sum().item()
        net.train()
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9), "iou": tp / max(tp + fp + fn, 1)}

    history = [{"iter": 0, **evaluate()}]
    print("before fine-tuning:", {k: round(v, 4) for k, v in history[0].items()}, flush=True)
    best, t0 = history[0]["f1"], time.time()
    torch.save({"model_state": {k: v.cpu() for k, v in net.state_dict().items()}}, OUT)
    net.train()
    batches = iter(loader)
    for it in range(1, iters + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):                      # accum x batch = effective batch (8 x 2 = 16, as on Colab)
            x, y = next(batches)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = net(x.to(dev))
            loss = loss_fn(logits.float(), y.to(dev)) / accum
            loss.backward()
        loss = loss * accum
        opt.step()
        sched.step()
        if it % 50 == 0 and it % eval_every:
            print(f"iter {it:5d}  loss {loss.item():.3f}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if it % eval_every == 0 or it == iters:
            m = evaluate()
            history.append({"iter": it, "loss": loss.item(), "minutes": (time.time() - t0) / 60, **m})
            flag = ""
            if m["f1"] > best:
                best = m["f1"]
                torch.save({"model_state": {k: v.cpu() for k, v in net.state_dict().items()}}, OUT)
                flag = "  <- saved"
            print(f"iter {it:5d}  loss {loss.item():.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  IoU {m['iou']:.3f}  {(time.time() - t0) / 60:.1f} min{flag}", flush=True)
            HIST.write_text(json.dumps({"device": str(dev), "iters": iters, "batch": batch * accum, "lr": lr,
                                        "history": history, "best_val_f1": best}, indent=1))

    net.load_state_dict(torch.load(OUT, map_location=dev, weights_only=True)["model_state"])
    checks = {t: {k: round(v, 4) for k, v in evaluate(t).items()} for t in (0.3, 0.4, 0.5)}
    print("best checkpoint, threshold check:", checks, flush=True)
    HIST.write_text(json.dumps({"device": str(dev), "iters": iters, "batch": batch * accum, "lr": lr, "history": history,
                                "best_val_f1": best, "threshold_check": checks}, indent=1))
    ScratchUNet().load_state_dict(torch.load(OUT, map_location="cpu", weights_only=True)["model_state"], strict=True)
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.0f} MB), loads strict in the app's architecture", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--zip", required=True)
    t = sub.add_parser("train")
    t.add_argument("--iters", type=int, default=2000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--accum", type=int, default=2, help="gradient accumulation steps (effective batch = batch x accum)")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    t.add_argument("--eval-every", type=int, default=500)
    a = ap.parse_args()
    prepare(a.zip) if a.cmd == "prepare" else train(a.iters, a.batch, a.accum, a.lr, a.workers, a.eval_every)
