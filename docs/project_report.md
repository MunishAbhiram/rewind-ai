# Rewind AI: Deep-Learning Restoration of Old Photographs

*Project report, December 2026*

Every number in this report was measured on the project's own code. Where a figure comes from a phase report, that report is linked and holds the raw data.

---

## Abstract

Old photographs carry scratches, dust, tears, fading, yellowing, grain and blur. Repairing them by hand in an image editor takes skill and hours per photo. **Rewind AI** is a web application that restores a scanned photograph automatically in a few seconds. It chains five pretrained deep networks:

- a U-Net that finds damage (Microsoft BOPBTL);
- Big-LaMa, which inpaints the damaged pixels;
- GFPGAN v1.4, which restores faces;
- Real-ESRGAN, which recovers detail;
- DDColor, which colours the photo if the user asks for it.

A classical tone stage between them corrects fading. The project's own deep-learning experiment is a **fine-tuned damage detector**. The pretrained detector misses tears almost completely (recall 0.001), so it was fine-tuned on synthetic damage from the project's own degradation model. On synthetic test damage, overall F1 rose from 0.40 to 0.99. On real scanned photographs, however, it missed most real damage. Under an acceptance rule fixed before training it was **rejected**, and the app keeps the pretrained detector. This synthetic-to-real gap is reported as a finding.

On 50 held-out DIV2K photographs with synthetic damage, the full pipeline roughly halves the perceptual error of a classical baseline: LPIPS 0.265 against 0.523, and SSIM 0.743 against 0.545. The classical baseline scores higher on PSNR, which is the expected perception–distortion trade-off.

The app has a React frontend and a Flask + PyTorch backend. It runs locally on an Apple-silicon GPU in about 2–25 s per photo, depending on size. It can also run for a live demo on a free Colab GPU.

---

## 1. Problem statement

Physical photographs degrade in several ways:

- **Missing pixels:** scratches, dust, tears and flaking.
- **Tonal damage:** fading, sepia or yellow casts and stains.
- **Lost detail:** grain, blur and low scan resolution.

Each kind needs a different treatment, and a good restoration needs all of them, in the right order, without destroying the parts of the photo that are fine.

Existing tools fall short. Manual retouching is slow and needs expertise. Classical filters blur the image or leave damage behind. Commercial AI tools are closed, paid and send private family photos to remote servers.

The problem: **build an open, local, automatic restoration system** that:

- repairs the common damage types;
- keeps the original untouched;
- explains what it did;
- is evaluated honestly against non-AI baselines.

## 2. Objectives

1. Detect damage automatically and let the user correct it with a brush.
2. Fill damaged areas with plausible content without changing undamaged pixels.
3. Correct fading and colour casts, and keep black-and-white photos black-and-white unless colour is requested.
4. Restore faces and recover fine detail, with optional upscaling ×2.
5. Optionally colourise.
6. Use **real pretrained models only** (no simulated AI), with licences that permit use, and checkpoints verified by SHA-256.
7. Provide a polished, archival-style web interface with before/after comparison, zoom, a damage map, history and download.
8. **Measure** the quality of every stage against classical baselines on a standard dataset, and report it truthfully.
9. Add a custom-trained component where the pretrained models fail (tears).

## 3. Existing systems and their limitations

| Approach | Example | Limitation |
|---|---|---|
| Manual retouching | Photoshop healing brush, clone stamp | Slow; needs skill; not scalable |
| Classical image processing | Median and top-hat filters, Telea / Navier-Stokes inpainting, NL-means denoising | Cannot invent texture; blurs fine detail; damage detection is very imprecise (precision 0.10–0.47, measured in §8.1) |
| Single-purpose deep models | LaMa (inpainting), GFPGAN (faces), Real-ESRGAN (super-resolution) | Each solves one sub-problem; none finds damage; they must be combined and ordered correctly |
| Research restoration system | BOPBTL, "Bringing Old Photos Back to Life" (Wan et al., CVPR 2020) | Heavy triplet-domain VAE with old dependencies; its scratch detector misses tears and stains (measured in Phase 1) |
| Commercial services | MyHeritage, Remini and similar | Closed models; paid; photos uploaded to a third party; no measured quality |

## 4. Proposed system

Rewind AI is a modular pipeline of the best openly licensed model for each sub-problem, wrapped in a web app:

- **One loader:** the official checkpoints are loaded through `spandrel` (MIT), so there are no patched dependencies.
- **Lazy loading:** each model loads once, on first use, and stays resident.
- **Isolated failures:** a failed step is reported, and the pipeline continues with the previous image.
- **Original preserved:** the original is never modified. Inpainting is pasted back only inside the mask, and tests check this byte for byte.
- **Local first:** the whole system runs on the user's machine (Apple MPS, CUDA or CPU). A temporary GPU demo on Colab is also provided (§10).

### Pretrained versus custom-trained

| Component | Pretrained (used as published) | Custom work in this project |
|---|---|---|
| Damage detection | BOPBTL scratch U-Net (Microsoft, MIT) | Full-resolution and tiled inference. A fine-tune on our synthetic damage was trained and evaluated, then **rejected** for missing real damage (§7, §8.5) |
| Inpainting | Big-LaMa (Apache-2.0) | Checkpoint converted to a plain generator; mask dilation and feathered paste-back |
| Tone correction | none (classical) | Shared-channel levels, CLAHE on luminance, sepia/yellow cast removal, noise-robust monochrome test |
| Face restoration | GFPGAN v1.4 + facexlib (Apache-2.0 / MIT) | Strength blending; automatic skip when no face is found |
| Enhancement | Real-ESRGAN x2plus / general-x4v3 (BSD-3) | Overlapping cross-faded tiling (removed visible seams); GPU and CPU model choice |
| Colorization | DDColor tiny / large (Apache-2.0) | Input size fixed to the official 512 px |
| Synthetic damage | none | `utils/synthetic_damage.py`: scratches, dust, tears, sepia fading, grain, blur, with pixel-exact masks |

## 5. Architecture and workflow

### 5.1 System architecture

```mermaid
flowchart LR
    subgraph Browser["Browser: React 19 + TypeScript + Tailwind"]
        D[Dashboard<br/>upload · tools · history]
        E[Editor<br/>compare slider · zoom · damage map · brush · settings]
    end
    subgraph Server["Flask API (Python 3.11, PyTorch)"]
        A[REST routes<br/>/api/projects, /api/health]
        Q[Job queue<br/>1 worker]
        P[Restoration pipeline]
        R[Model registry<br/>lazy load, cached]
        S[(Storage<br/>uploads/ · outputs/ · meta.json)]
    end
    W[(weights/<br/>SHA-256 verified)]
    D -- "upload (multipart)" --> A
    E -- "restore options + mask" --> A
    E -- "poll progress" --> A
    A --> Q --> P --> R
    R --- W
    P --> S
    A --> S
```

### 5.2 Restoration workflow

```mermaid
flowchart TD
    U[Upload] --> V{Validate<br/>format · size · integrity}
    V -- rejected --> X[Readable error]
    V -- ok --> O[Store untouched original]
    O --> M{Auto-detect<br/>or manual mask?}
    M --> DET[Damage detection<br/>BOPBTL U-Net]
    DET --> MASK[Mask = detected ∪ painted]
    MASK --> INP{Mask &gt; 0.05 %?}
    INP -- yes --> LAMA[Inpaint with Big-LaMa<br/>paste back inside mask only]
    INP -- no --> TONE
    LAMA --> TONE[Tone correction<br/>levels · CLAHE · cast removal]
    TONE --> FACE{Faces found?<br/>RetinaFace}
    FACE -- yes --> GFP[GFPGAN v1.4<br/>blend by strength]
    FACE -- no --> ENH
    GFP --> ENH[Real-ESRGAN<br/>tiled, ×1 or ×2]
    ENH --> COL{Colorize<br/>requested?}
    COL -- yes --> DDC[DDColor tiny / large]
    COL -- no --> MONO[Keep monochrome]
    DDC --> SAVE[Save result + mask]
    MONO --> SAVE
```

### 5.3 Why this order

1. **Detect and inpaint first.** Every later stage would otherwise sharpen the scratches and make them part of the image.
2. **Tone before faces and enhancement.** GFPGAN and Real-ESRGAN were trained on normally exposed photos.
3. **Faces before enhancement.** GFPGAN works on aligned 512 px faces, and enhancing the background afterwards keeps both consistent.
4. **Colour last.** DDColor works best on a clean, sharp grey image.

The ablation in §8.3 confirms that each stage helps.

## 6. Models: explanation and justification

| Stage | Model and paper | How it works | Why chosen |
|---|---|---|---|
| Damage detection | **BOPBTL scratch detector**, U-Net with 37.6 M parameters (Wan et al., CVPR 2020) | Encoder–decoder with skip connections; outputs a per-pixel damage probability, thresholded at 0.4 | The only openly licensed (MIT) detector trained for old-photo scratches; IoU 0.75 at full resolution in Phase 1 |
| Inpainting | **Big-LaMa**, 51 M parameters (Suvorov et al., WACV 2022) | Fast Fourier convolutions give an image-wide receptive field in early layers; trained with large masks and a perceptual loss | Best measured fill (§8.2); fills long thin scratches and large holes; Apache-2.0 |
| Face restoration | **GFPGAN v1.4** (Wang et al., CVPR 2021) | A U-Net degradation-removal module conditions a pretrained StyleGAN2 face prior through spatial feature transforms | LPIPS 0.75 → 0.078 on a degraded face (Phase 1). CodeFormer was considered, but its licence is non-commercial |
| Enhancement | **Real-ESRGAN** x2plus and general-x4v3 (Wang et al., ICCVW 2021) | RRDB generator trained with a high-order synthetic degradation model and a GAN loss | Built for real-world degradations (noise, blur, JPEG); a small fast variant for CPU |
| Colorization | **DDColor** tiny and large (Kang et al., ICCV 2023) | Dual decoders: a pixel decoder plus a query-based colour decoder that learns colour tokens | State of the art on ImageNet colorization; Apache-2.0; colourfulness matches real photos (§8.4) |

All weights come from the authors' official releases (or the Hugging Face repositories those releases link to). `backend/scripts/download_weights.py` checks each file's SHA-256.

## 7. Dataset and methodology

### 7.1 Data

| Use | Data | Notes |
|---|---|---|
| Fine-tuning (train) | DIV2K train 0001–0750 (Agustsson & Timofte, CVPRW 2017) | 2K-resolution natural photos; academic-use licence |
| Fine-tuning (validation) | DIV2K train 0751–0800, 400 fixed crops | Used only to pick the best checkpoint |
| **Test** (all reported metrics) | DIV2K **valid** 0801–0850, 50 images, 512×512 centre crops | Never seen in training |
| Qualitative real-world check | 6 public-domain old photographs from Wikimedia Commons | Sources listed in `docs/phase4_samples/SOURCES.md` |

### 7.2 Synthetic damage

Real damaged photos have no clean ground truth, so the standard method is used: clean photos are damaged with a known process, and the pixel-exact damage mask is kept. `utils/synthetic_damage.py` adds, with a seeded random generator:

- **scratches:** thin, bright or dark, curved polylines;
- **dust:** small bright and dark specks;
- **tears:** a jagged white region along one edge;
- **ageing:** grey conversion, sepia fading, film grain and blur.

### 7.3 Fine-tuning procedure

| Setting | Value |
|---|---|
| Initialisation | Pretrained BOPBTL weights, so the model keeps its scratch and dust skill |
| Input | Random photo, random rescale (0.35–1.0), 256×256 crop, random flip, then random damage; 1 crop in 8 left undamaged to control false positives |
| Loss | Binary cross-entropy (positive weight 4) + Dice loss, for class imbalance |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4, one-cycle schedule |
| Schedule | 2000 iterations × effective batch 16 (8 × 2 gradient accumulation) = 32 000 synthetic samples, bfloat16 mixed precision |
| Model selection | Best validation F1, checked every 500 iterations |
| Hardware | Apple M5 GPU (MPS), 110 min. A first run on a Colab T4 reached the same validation F1, but its weights were lost when the runtime was recycled (Phase 5 report, Part B) |
| Acceptance rule (set beforehand) | Keep the fine-tune only if tear recall and overall F1 improve on the test set, scratch and dust F1 do not drop much, and the six real photos are not worse |

### 7.4 Metrics

- **PSNR:** pixel fidelity, in dB.
- **SSIM:** structural similarity.
- **LPIPS** (AlexNet): learned perceptual distance; agrees best with human judgement.
- **Brightness-matched PSNR:** removes global exposure differences that no method can recover after fading.
- **Detection:** precision, recall, F1 and IoU of the damage mask.
- **Colourfulness:** Hasler and Süsstrunk's colourfulness measure.

### 7.5 Baselines

| Task | Classical baseline |
|---|---|
| Detection | Morphological top-hat |
| Inpainting | OpenCV Telea, OpenCV Navier-Stokes |
| Full restoration | Top-hat mask → Telea → NL-means denoising → the same tone correction |

## 8. Evaluation and results

All results are on the 50-image test set, measured on an Apple M5 GPU (MPS). Full tables with standard deviations are in [phase5_evaluation.md](phase5_evaluation.md), and the raw data is in `evaluation/results/`.

### 8.1 Damage detection (pretrained)

| Detector | Scratches F1 | Dust F1 | Tear recall | All damage F1 (P / R) |
|---|---|---|---|---|
| Pretrained BOPBTL | **0.876** | **0.805** | 0.001 | 0.398 (0.769 / 0.268) |
| Classical top-hat | 0.237 | 0.186 | 1.000 | **0.632** (0.465 / 0.986) |

### 8.2 Inpainting (true mask given)

| Method | PSNR | SSIM | LPIPS ↓ |
|---|---|---|---|
| **Big-LaMa** | **28.11** | **0.942** | **0.031** |
| Navier-Stokes | 26.79 | 0.929 | 0.073 |
| Telea | 26.67 | 0.927 | 0.074 |

### 8.3 Full restoration and ablation

| Method | PSNR | SSIM | LPIPS ↓ |
|---|---|---|---|
| Damaged input | 14.60 | 0.580 | 0.565 |
| Classical pipeline | **17.01** | 0.545 | 0.523 |
| **Rewind AI** | 16.06 | **0.743** | **0.265** |
| without damage repair | 15.34 | 0.672 | 0.499 |
| without tone correction | 15.66 | 0.658 | 0.314 |
| without enhancement | 14.92 | 0.615 | 0.456 |

Rewind halves the perceptual error of the classical pipeline. The classical pipeline wins PSNR because smoothing averages away errors. This is the perception–distortion trade-off described by Blau and Michaeli (CVPR 2018), and the samples in `evaluation/results/` show it: the classical output is smeared, Rewind's is sharp. Each stage contributes. Face restoration had no effect here only because DIV2K crops contain almost no faces.

### 8.4 Colorization

| Method | LPIPS ↓ | Colourfulness |
|---|---|---|
| Grey | 0.225 | 0 |
| DDColor tiny | 0.158 | 44.6 |
| DDColor large | **0.157** | 46.4 |
| Real colours | – | 44.4 |

### 8.5 Fine-tuned damage detector

*See [phase5_evaluation.md, Part B](phase5_evaluation.md#part-b--fine-tuning-the-damage-detector) for the full before/after tables, training curve and real-photo check.*

| Detector | Test: scratches F1 | Test: dust F1 | Test: tear recall | Test: all F1 | Real damaged scans |
|---|---|---|---|---|---|
| Pretrained BOPBTL | 0.876 | 0.805 | 0.001 | 0.398 | Finds most visible scratches and flaking |
| Fine-tuned (ours) | **0.975** | **0.970** | **1.000** | **0.991** | **Misses most real damage** (e.g. 0.11% flagged vs 8.66% on the heavily damaged Bjornson group photo) |

Validation F1 rose from 0.723 to 0.972 over 2000 iterations. On the synthetic test set the fine-tune beats the pretrained model on every class. But that test damage comes from the same generator used in training. On the six real scans the fine-tuned model flags almost nothing, and the overlays show it missing scratches and flaked emulsion the pretrained model finds. It had learned the generator's narrow idea of damage (clean, high-contrast strokes on sharp photos), not real damage.

The acceptance rule required "real photos not worse", so the fine-tune was **rejected** and the pretrained detector stays in the app. The result is still useful: a large in-distribution gain can hide a real-world loss, which is why the real-photo check was set before training.

### 8.6 Speed and robustness

- **Speed:** 1.8 s per 512 px photo on Apple M5 (MPS); 15–25 s for a 2–6 MP scan; 8.7 s for a 512 px photo on CPU.
- **Tests:** 46 automated end-to-end and edge-case tests pass. They cover 10 file formats, 8 kinds of bad file, size limits, a 36 MP photo, extreme aspect ratios, manual masks, queueing, restart recovery, CPU-only running, tile seams and colour balance.
- **Bugs found:** testing found and fixed 7 defects, including tile seams, a blue colour cast, white 16-bit scans and sepia not being recognised as monochrome (see the Phase 4 and 5 reports).

## 9. Limitations and future work

| Limitation | Evidence | Possible future work |
|---|---|---|
| Synthetic damage is only an approximation of real damage | The fine-tuned detector scored F1 0.99 on synthetic damage but missed most real damage, and was rejected (§8.5) | Hand-annotate a small set of real damaged scans for training and validation; richer synthetic damage; regularise toward the pretrained model |
| Tears are still not detected automatically | Pretrained tear recall 0.001 (§8.1) | Same as above; meanwhile users can paint tears with the manual mask brush |
| Stains and large missing regions are not filled | Phase 4, the McRae stain and the bridge corners | Stain segmentation; diffusion-based inpainting for large holes |
| Printed halftone photos turn into crosshatch patterns | Phase 4, Ada Stoddard | A descreening step before enhancement |
| GFPGAN can invent identity details | Phase 1 observation | Offer CodeFormer's fidelity slider (licence allowing); show the face strength clearly |
| Colorization is a plausible guess, not the truth | §8.4 | User colour hints (exemplar-based colorization) |
| No free permanent cloud hosting | Free tiers lack the 3–6 GB of RAM needed (Phase 1 §5) | Paid GPU hosting or ONNX/quantised models for small servers |
| Single-user design: one job at a time, shared history | By design | User accounts and per-user storage for multi-user use |

## 10. Deployment

| Mode | How | Status |
|---|---|---|
| **Local (main)** | `./setup.sh` once, then `./run.sh`; one server at `http://127.0.0.1:5050` serves the API and the built frontend | Working; tested |
| Development | Backend `python app.py` + frontend `npm run dev` (Vite proxy) | Working |
| **Live demo on a free GPU** | `deploy/colab_demo.ipynb` on a Colab T4: uploads the code zip, downloads the weights, starts the app, prints a private link (and optionally a public Cloudflare quick-tunnel link) | Temporary only: ends when the Colab session ends (idle ≈ 90 min, at most 12 h) |
| Permanent free hosting | Not offered | The models need 3–6 GB of RAM and ideally a GPU; free tiers (Render 512 MB, Hugging Face compute Spaces now paid) cannot run them. Hosting only the static frontend elsewhere is possible (`VITE_API_URL`) but would still need this backend running |

## 11. Conclusion

Rewind AI shows that combining specialised, openly licensed pretrained networks in a careful order gives restorations that are clearly better than classical image processing: LPIPS 0.265 against 0.523 on 50 held-out photos, with every stage contributing.

The project also measured where pretrained models fall short. The scratch detector misses tears entirely. The project fine-tuned it on synthetic damage: on synthetic test damage it improved sharply (F1 0.40 → 0.99), but it missed most damage on real scans. Under the acceptance rule fixed before training it was rejected. This shows that synthetic training data alone is not enough for this task, and that real-photo checks are essential.

The application is fully local, keeps the original photo untouched, explains every step it takes, and is covered by 46 automated tests. Its main limits are stains, large missing regions and halftone prints, and permanent free hosting is not possible for models of this size. These are reported plainly, along with the metric (PSNR) on which the classical baseline wins.

## References

1. Wan, Z. et al. *Bringing Old Photos Back to Life.* CVPR 2020.
2. Suvorov, R. et al. *Resolution-robust Large Mask Inpainting with Fourier Convolutions (LaMa).* WACV 2022.
3. Wang, X. et al. *Towards Real-World Blind Face Restoration with Generative Facial Prior (GFPGAN).* CVPR 2021.
4. Wang, X. et al. *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data.* ICCV Workshops 2021.
5. Kang, X. et al. *DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders.* ICCV 2023.
6. Ronneberger, O. et al. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
7. Agustsson, E. & Timofte, R. *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study (DIV2K).* CVPR Workshops 2017.
8. Zhang, R. et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018.
9. Wang, Z. et al. *Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM).* IEEE TIP 2004.
10. Blau, Y. & Michaeli, T. *The Perception-Distortion Tradeoff.* CVPR 2018.
11. Telea, A. *An Image Inpainting Technique Based on the Fast Marching Method.* Journal of Graphics Tools 2004.
12. Bertalmío, M., Bertozzi, A. & Sapiro, G. *Navier-Stokes, Fluid Dynamics, and Image and Video Inpainting.* CVPR 2001.
13. Hasler, D. & Süsstrunk, S. *Measuring Colourfulness in Natural Images.* SPIE 2003.
14. Milletari, F. et al. *V-Net (Dice loss).* 3DV 2016.
