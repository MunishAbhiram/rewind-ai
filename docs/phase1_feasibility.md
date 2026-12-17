# Rewind AI — Phase 1 Feasibility Report

*Date: 16 December 2026 · Test machine: Apple M5, 16 GB unified memory, macOS (arm64) · Python 3.11.18, PyTorch 2.15.0*

Every number in this report was measured by [`feasibility/test_models.py`](../feasibility/test_models.py). Raw output is in `feasibility/results/report_mps.json` and `report_cpu.json`; output images are in `feasibility/results/`.

---

## 1. Final model stack

| Task | Model chosen | Source of weights | Licence | Size | Loaded via |
|---|---|---|---|---|---|
| Damage detection | **BOPBTL scratch-detection U-Net** (Wan et al., CVPR 2020) | `microsoft/Bringing-Old-Photos-Back-to-Life` release v1.0, `checkpoints/detection/FT_Epoch_latest.pt` | MIT | 452 MB file, 37.6 M params | Architecture vendored in `backend/models/scratch_detector_arch.py`, strict `load_state_dict` |
| Inpainting | **Big-LaMa** (Suvorov et al., WACV 2022) | `smartywu/big-lama` on Hugging Face (the link in the official `advimman/lama` README) | Apache-2.0 | 410 MB ckpt → 205 MB generator, 51.0 M params | `spandrel` after a one-time conversion (`scripts/convert_lama_checkpoint.py`) |
| Face restoration | **GFPGAN v1.4** (Wang et al., CVPR 2021) | `TencentARC/GFPGAN` release v1.3.0 | Apache-2.0 (some bundled third-party parts have their own licences, see GFPGAN `LICENSE`) | 333 MB | `spandrel` + `facexlib` RetinaFace detector and ParseNet (the same helpers the official `gfpgan` package uses) |
| Enhancement / super-resolution | **Real-ESRGAN x2plus** (default) and **realesr-general-x4v3** (fast/CPU) | `xinntao/Real-ESRGAN` releases v0.2.1 / v0.2.5.0 | BSD-3-Clause | 64 MB / 4.7 MB | `spandrel` |
| Colorization | **DDColor** — `paper_tiny` (default) and `modelscope` (high quality, optional) | `piddnad/ddcolor_*` on Hugging Face | Apache-2.0 | 210 MB / 870 MB (55 M / 228 M params) | `spandrel-extra-arches` |

All checkpoints come from the authors' own release pages or the Hugging Face repos those pages link to. `backend/scripts/download_weights.py` re-downloads them and verifies the SHA-256 of each one.

### Why `spandrel` instead of each repo's own package

`spandrel` (MIT, maintained by the chaiNNer project) contains each architecture's code copied from the official repositories and loads the **unmodified official checkpoints**. That avoids three practical problems we would otherwise hit:

- `basicsr` (needed by the `gfpgan` and `realesrgan` pip packages) imports `torchvision.transforms.functional_tensor`, which no longer exists in current torchvision, so it needs patching.
- The LaMa repo pins old `pytorch-lightning`, `hydra` and `kornia` versions.
- DDColor ships as its own `basicsr` fork.

With `spandrel` there is one environment, one loader and no patched dependencies. The results are the same as the official networks because the weights and layer definitions are the same. GFPGAN is called with the official `[-1, 1]` input convention and the official `facexlib` align/paste-back pipeline.

---

## 2. Measured results

### 2.1 Runtime (single image, model already loaded, after one warm-up run)

| Model | Input | Apple GPU (MPS) | CPU only |
|---|---|---|---|
| Scratch detector | 512 px, full-size mode | 0.17 s | 0.77 s |
| Big-LaMa | 512 × 512 | 0.23 s | 0.99 s |
| GFPGAN v1.4 (detect + restore + paste) | 512 × 512, 1 face | 0.38 s | 1.60 s |
| Real-ESRGAN x2plus | 256 → 512 | 0.18 s | 2.16 s |
| Real-ESRGAN x2plus | 1024 × 683 → 2048 × 1366 | 2.06 s | 20.3 s |
| realesr-general-x4v3 | 256 → 1024 | 0.05 s | 0.45 s |
| DDColor tiny | 512 × 512 | 0.13 s | 0.50 s |
| DDColor modelscope (large) | 512 × 512 | 0.28 s | 1.21 s |
| Chain: inpaint → x2 → colorize | 512 → 1024 | 1.2 s | 10.8 s |

Peak memory with every model plus the LPIPS evaluator loaded on CPU: **5.9 GB** (measured with `/usr/bin/time -l`).

### 2.2 Quality (ground truth = clean scikit-image "astronaut" photo, NASA, public domain)

**Damage detection** (synthetic scratches + dust; pixel-exact ground-truth mask)

| Setting | IoU | Precision | Recall |
|---|---|---|---|
| Official default (resize to 256 px, threshold 0.4) | 0.495 | 0.514 | 0.931 |
| Full resolution, threshold 0.4 | 0.748 | 0.764 | 0.973 |
| Full resolution, 10 random damage seeds | mean 0.741 (min 0.699, max 0.783) | — | — |
| Clean photo ("coffee"), fraction of pixels wrongly flagged | 1.6 % | — | — |
| **Tear** along an edge | **0.005** | — | 0.005 |
| **Brown water stain** | — | — | **0.000** |

**Inpainting** with the ground-truth mask, dilated by 2 px (higher is better for PSNR and SSIM, lower is better for LPIPS)

| Method | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Damaged input | 22.56 | 0.888 | 0.473 |
| OpenCV Telea (classical baseline) | 34.71 | 0.957 | 0.036 |
| **Big-LaMa** | **36.69** | **0.961** | **0.017** |

**Face restoration** (face crop only; input downscaled ×4, blurred, noised and JPEG q40)

| Method | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Degraded input | 19.67 | 0.486 | 0.751 |
| **GFPGAN v1.4** | 20.30 | 0.583 | **0.078** |

Face detector: 1/1 face found in the portrait, 0 false faces in the no-face photo. Face restoration can therefore be skipped automatically.

**Super-resolution ×2** (from a 256 px downscale)

| Method | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Bicubic | 30.63 | 0.943 | 0.099 |
| Real-ESRGAN x2plus | 27.12 | 0.875 | 0.102 |
| realesr-general-x4v3 (then resized to ×2) | 27.64 | 0.905 | 0.112 |

**Colorization** (grayscale → colour, compared with the true colours)

| Method | PSNR | SSIM | LPIPS | Mean saturation |
|---|---|---|---|---|
| Grayscale (no colour) | 17.88 | 0.903 | 0.186 | 0 |
| DDColor tiny | 16.32 | 0.806 | 0.248 | 105.5 |
| DDColor modelscope | 15.83 | 0.810 | 0.246 | 103.4 |

### 2.3 How to read these numbers

- **Real-ESRGAN scores lower than bicubic on PSNR and SSIM.** This is expected, and it is a known property of GAN-based super-resolution: it generates plausible texture rather than the exact original pixels, and PSNR penalises that. The output looks visibly sharper (see `sr_RealESRGAN_x2plus.png`). In the evaluation phase it should be judged by a perceptual metric and by side-by-side viewing, and this should be stated in the documentation.
- **Colorization PSNR is a weak metric.** One grey value can correspond to many valid colours. DDColor gave the suit a different colour than the real orange, which is plausible but "wrong" by PSNR. Visually, `modelscope` looks more natural, while `tiny` leans towards purple and pink tones.
- **GFPGAN** barely moves PSNR but cuts LPIPS from 0.75 to 0.08. It produces a sharp, realistic face, and some fine identity details are invented by the model. This needs to be said in the demo and the documentation.
- **The damage-detection IoU is optimistic.** Our synthetic scratches resemble the synthetic data the BOPBTL detector was partly trained on. Real scanned photographs will score lower. We will measure on hand-annotated real scans in Phase 5.

---

## 3. Gaps found and how the design handles them

| Gap | Evidence | Decision |
|---|---|---|
| The pretrained detector finds **scratches and dust only**, not tears, stains or missing corners | Tear recall 0.5 %, stain recall 0 % | **Custom training (the project's own deep-learning contribution):** fine-tune the BOPBTL U-Net on Colab using `backend/utils/synthetic_damage.py`, extended with tears, stains and missing regions. It will be reported separately from the pretrained results, with before/after IoU on a held-out set. |
| Stains and fading are tonal problems, not missing pixels | Stains are not "holes" that LaMa should invent content for | Handle them in a classical **tone stage**: per-channel levels, CLAHE on luminance and stain colour-cast correction. Only true holes go to LaMa. |
| Detector false positives on clean photos (1.6 %) | `clean_photo_flagged_fraction` | Skip inpainting when the mask covers less than a small area threshold; remove specks with morphological opening; show the mask so the user can edit it (manual brush). |
| Detector is weaker at the official 256 px setting | IoU 0.50 vs 0.75 | Run detection at full resolution, tiled above about 1500 px. |
| Real-ESRGAN x2 is slow on CPU (20 s at 1024 px) | Runtime table | Default to `realesr-general-x4v3` on CPU and x2plus on a GPU (MPS/CUDA); cap the output long side. |
| LaMa official checkpoint pickles Lightning objects | `UnpicklingError` on first run | One-time conversion to a plain generator state dict (done, 51.0 M params, matching the paper). |
| Spandrel defaults DDColor to 256 px | Official `config.json` says 512 | Set `input_size=(512, 512)` after loading. |

---

## 4. Alternatives considered

| Candidate | Verdict |
|---|---|
| **CodeFormer** (face) | Often better fidelity than GFPGAN, but licensed under **S-Lab License 1.0 (non-commercial)**. Acceptable for coursework; kept as an optional comparison only. GFPGAN stays the default. |
| **BOPBTL full restoration network** (MIT) | Its triplet-domain VAE needs about 1.1 GB of checkpoints and custom code, and overlaps with LaMa + Real-ESRGAN. We use only its detector. |
| **DeOldify** (colour) | Older; DDColor scores better in the DDColor paper and has a clean Apache-2.0 licence. |
| **Generic segmentation models (SAM, DeepLab)** | Not trained to find scratches. A promptable model like SAM could help the manual-marking tool later; not needed for automatic detection. |
| **LaMa TorchScript export** (Sanster/IOPaint) | Works, but it is a third-party re-export. We use the official checkpoint instead. |

---

## 5. Hosting reality check

| Option | What it offers | Fits Rewind AI? |
|---|---|---|
| **Local (this Mac)** | MPS GPU, about 1–3 s per photo | **Yes — primary demo setup** |
| Hugging Face Spaces | The docs now say compute Spaces (Gradio/Docker) **require a paid plan**; only static Spaces are free. CPU Upgrade (8 vCPU, 32 GB) costs $0.03/h. | Backend: not free. Frontend: yes, as a static Space. |
| Render free | 512 MB RAM, less than 1 CPU | **No** — the models need 3–6 GB |
| Netlify / Vercel / GitHub Pages | Static hosting | Yes, for the React frontend only |
| Google Colab (free GPU) + a Cloudflare quick tunnel | T4 GPU, session-limited | Workable for a **temporary** live demo; not permanent hosting |

**Recommendation:** treat full local inference as the main deliverable. Deploy the frontend as a static site whose backend URL is configurable, so it can point at `localhost` or at a temporary Colab tunnel during a demo. We will not promise free permanent cloud inference.

---

## 6. Reproduce

```bash
brew install uv
cd rewind-ai/backend
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download_weights.py          # about 1.3 GB, SHA-256 verified
.venv/bin/python ../feasibility/test_models.py --device mps   # or --device cpu
```

The LPIPS metric downloads torchvision's AlexNet weights (233 MB) the first time it runs.
