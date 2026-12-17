"""Builds notebooks/finetune_damage_detector.ipynb.

The notebook embeds the app's own damage generator and detector architecture, copied from
backend/ at build time, so Colab trains exactly what the app runs. Rebuild after changing either file:

    python3 notebooks/build_finetune_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = (ROOT / "backend/models/scratch_detector_arch.py").read_text()
DAMAGE = (ROOT / "backend/utils/synthetic_damage.py").read_text()

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Rewind AI: fine-tune the damage detector

The pretrained Microsoft BOPBTL scratch detector finds thin scratches and dust well, but misses **tears**
and large damaged areas (Phase 1/5 measurements: tear recall ≈ 0). This notebook fine-tunes it on
**DIV2K train** photos (0001–0800) with the app's synthetic damage generator (scratches, dust, tears, fading, noise, blur).

* Images 0001–0750 are used for training, 0751–0800 for validation. The app's evaluation uses the
  **validation** set (0801–0850), so it never sees training images.
* Training starts from the pretrained weights with a small learning rate, so the model keeps what it already knows.
* Output: `damage_detector_finetuned.pth` (≈ 150 MB). Put it in `rewind-ai/backend/weights/` and the app uses it automatically.

**Before running:** *Runtime → Change runtime type → T4 GPU*. Then *Runtime → Run all*.
Total time ≈ 45–75 min (download ≈ 5 min, training ≈ 30–60 min). Keep this tab open while it runs.

Licences: BOPBTL weights MIT (Microsoft); DIV2K is for academic research use (Agustsson & Timofte, CVPRW 2017).
""")

code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch; assert torch.cuda.is_available(), "Select a GPU runtime: Runtime -> Change runtime type -> T4 GPU"
""")

md("## 1. The app's code (embedded at build time)")
code("%%writefile scratch_detector_arch.py\n" + ARCH)
code("%%writefile synthetic_damage.py\n" + DAMAGE)

md("## 2. Download the pretrained detector and DIV2K train")
code('''
import hashlib, io, os, shutil, zipfile, requests

class RangeFile(io.RawIOBase):
    """Seekable view of a remote file: zipfile reads one member without downloading the whole 1.9 GB zip."""
    def __init__(self, url):
        self.url = requests.head(url, allow_redirects=True, timeout=60).url
        self.size = int(requests.head(self.url, timeout=60).headers["Content-Length"]); self.pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]; return self.pos
    def readinto(self, b):
        if self.pos >= self.size: return 0
        end = min(self.pos + len(b), self.size) - 1
        d = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120).content
        b[:len(d)] = d; self.pos += len(d); return len(d)

PRE = "bopbtl_scratch_detector.pt"
SHA = "b2d7ab04e9b3885c6b1991bb7a0b823129dd6e3ac078a9fd059ebd2a7ba59a95"
URL = "https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip"
if not os.path.exists(PRE):
    with zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=1 << 22)) as z, \\
         z.open("checkpoints/detection/FT_Epoch_latest.pt") as src, open(PRE, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 22)
h = hashlib.sha256(open(PRE, "rb").read()).hexdigest()
assert h == SHA, f"checksum mismatch: {h}"
print("pretrained detector verified")
''')
code('''
%%bash
if [ ! -d DIV2K_train_HR ]; then
  wget -q --show-progress https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
  unzip -q DIV2K_train_HR.zip && rm DIV2K_train_HR.zip
fi
ls DIV2K_train_HR | wc -l
''')

md("""
## 3. Training data

Each sample: a random photo, randomly rescaled (so damage appears at different relative sizes, as on scans of
different resolution), a random 256×256 crop, then random synthetic damage. The label is the exact damage mask.
About 1 in 8 samples has no damage at all, so the model learns not to flag clean texture.
""")
code('''
import glob, random, cv2, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from synthetic_damage import degrade

files = sorted(glob.glob("DIV2K_train_HR/*.png"))
train_files = [f for f in files if int(os.path.basename(f)[:4]) <= 750]
val_files = [f for f in files if int(os.path.basename(f)[:4]) > 750]
print(len(train_files), "train /", len(val_files), "validation photos")
CROP = 256
cache = {}

def load(f, long_side=1024):
    """Photos are shrunk once (the app detects at <= 1024 px) and kept in RAM (~2.5 GB for 800 photos)."""
    if f not in cache:
        im = cv2.imread(f); s = long_side / max(im.shape[:2])
        cache[f] = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cache[f]

def sample(f, rng):
    im = load(f)
    s = rng.uniform(max(0.35, (CROP + 1) / min(im.shape[:2])), 1.0)   # never smaller than the crop
    if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y = rng.integers(0, im.shape[0] - CROP + 1); x = rng.integers(0, im.shape[1] - CROP + 1)
    crop = im[y:y + CROP, x:x + CROP]
    if rng.random() < 0.5: crop = crop[:, ::-1]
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
    def __init__(self, files, n, fixed=False): self.files, self.n, self.fixed = files, n, fixed
    def __len__(self): return self.n
    def __getitem__(self, i):
        rng = np.random.default_rng(i if self.fixed else None)      # validation = same samples every time
        return sample(self.files[i % len(self.files)] if self.fixed else rng.choice(self.files), rng)

for f in files: load(f)                                              # warm the cache once (~3 min)
val_x, val_y = map(torch.stack, zip(*[Synthetic(val_files, 400, fixed=True)[i] for i in range(400)]))
print("validation set:", tuple(val_x.shape), f"{val_y.mean():.2%} damaged pixels")
''')

md("## 4. Fine-tune")
code('''
import time, torch.nn.functional as F
from scratch_detector_arch import ScratchUNet

dev = "cuda"
net = ScratchUNet()
net.load_state_dict(torch.load(PRE, map_location="cpu", weights_only=True)["model_state"], strict=True)
net.to(dev)

ITERS, BATCH, LR = 6000, 16, 1e-4
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=ITERS, pct_start=0.05)
loader = DataLoader(Synthetic(train_files, ITERS * BATCH), batch_size=BATCH, num_workers=os.cpu_count(),
                    persistent_workers=True)

def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(4.0, device=dev))
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice

@torch.no_grad()
def evaluate(threshold=0.4):
    net.eval(); tp = fp = fn = 0
    for i in range(0, len(val_x), 32):
        p = torch.sigmoid(net(val_x[i:i + 32].to(dev))) >= threshold
        y = val_y[i:i + 32].to(dev) > 0
        tp += (p & y).sum().item(); fp += (p & ~y).sum().item(); fn += (~p & y).sum().item()
    net.train()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9), "iou": tp / max(tp + fp + fn, 1)}

history = [{"iter": 0, **evaluate()}]
print("before fine-tuning:", history[0])
best, t0 = history[0]["f1"], time.time()
torch.save({"model_state": net.state_dict()}, "damage_detector_finetuned.pth")
net.train()
for it, (x, y) in enumerate(loader, 1):
    loss = loss_fn(net(x.to(dev, non_blocking=True)), y.to(dev, non_blocking=True))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if it % 500 == 0 or it == ITERS:
        m = evaluate(); history.append({"iter": it, "loss": loss.item(), **m})
        flag = ""
        if m["f1"] > best:
            best = m["f1"]; torch.save({"model_state": net.state_dict()}, "damage_detector_finetuned.pth"); flag = "  <- saved"
        print(f"iter {it:5d}  loss {loss.item():.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  "
              f"F1 {m['f1']:.3f}  IoU {m['iou']:.3f}  {(time.time() - t0) / 60:.1f} min{flag}")
    if it >= ITERS: break
''')

md("## 5. Check and download")
code('''
import json
net.load_state_dict(torch.load("damage_detector_finetuned.pth", weights_only=True)["model_state"])
for t in (0.3, 0.4, 0.5):
    print(f"threshold {t}:", {k: round(v, 3) for k, v in evaluate(t).items()})
json.dump(history, open("finetune_history.json", "w"), indent=1)

# the app loads it exactly like this:
ScratchUNet().load_state_dict(torch.load("damage_detector_finetuned.pth", map_location="cpu", weights_only=True)["model_state"], strict=True)
print("checkpoint loads in the app's architecture:", os.path.getsize("damage_detector_finetuned.pth") / 1e6, "MB")

from google.colab import files
files.download("damage_detector_finetuned.pth")
files.download("finetune_history.json")
''')

md("""
Put **damage_detector_finetuned.pth** into `rewind-ai/backend/weights/` and keep
**finetune_history.json** for the report (`rewind-ai/evaluation/results/`). Then, on the Mac:

```bash
cd rewind-ai/backend
.venv/bin/python ../evaluation/evaluate.py --only detect --detector weights/damage_detector_finetuned.pth
```
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks/finetune_damage_detector.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
