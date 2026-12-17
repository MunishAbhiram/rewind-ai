# Rewind AI — Phase 5: Evaluation and detector fine-tuning

*Status: **complete.** Part A measured the pretrained system. Part B fine-tuned the damage detector, then **rejected** the result: it scored far better on synthetic test damage but missed most real damage on real scans. The app keeps the pretrained detector.*

## Part A — Measured quality

### Method

Real old photos have no "correct answer" to compare against, so the standard approach is used: take clean photos, damage them with a known process, restore them, and compare with the original.

- **Test photos:** the first 50 images of the DIV2K validation set (0801–0850), a standard image-restoration benchmark. Each is scaled so its short side is 512 px and centre-cropped to 512×512.
- **Damage:** the project's synthetic damage generator (`backend/utils/synthetic_damage.py`). It turns the photo black-and-white, fades it with a sepia cast, adds blur, film-grain noise, 6 scratches, 120 dust specks and a torn edge. Each photo uses a fixed random seed, so the test is repeatable.
- **Metrics:**
  - **PSNR** (pixel accuracy, higher is better).
  - **SSIM** (structural similarity, higher is better).
  - **LPIPS** (perceptual distance from a neural network, lower is better; it best matches how people judge image quality).
  - Detection: precision, recall, F1 and IoU of the damage mask.
- **Baselines:** classical image processing with no AI:
  - Detection: morphological top-hat.
  - Inpainting: OpenCV Telea and Navier-Stokes.
  - Full restoration: top-hat mask, Telea inpainting, non-local-means denoising, then the same tone correction.
- **Device:** Apple M5 GPU (MPS). Full numbers: [evaluation/results/results.json](../evaluation/results/results.json). How to rerun: [evaluation/README.md](../evaluation/README.md).

### 1. Damage detection

| Detector | Damage | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| Pretrained BOPBTL | scratches | 0.790 | **0.982** | **0.876** | **0.779** |
| Pretrained BOPBTL | dust | 0.700 | **0.946** | **0.805** | **0.673** |
| Pretrained BOPBTL | tear | 0.044 | **0.001** | 0.001 | 0.001 |
| Pretrained BOPBTL | all together | 0.769 | 0.268 | 0.398 | 0.248 |
| Classical top-hat | scratches | 0.135 | 0.974 | 0.237 | 0.134 |
| Classical top-hat | dust | 0.104 | 0.916 | 0.186 | 0.103 |
| Classical top-hat | tear | 0.451 | 1.000 | 0.622 | 0.451 |
| Classical top-hat | all together | 0.465 | 0.986 | 0.632 | 0.462 |

The pretrained detector is excellent on scratches and dust, with about 6 times the precision of the classical method at similar recall. It **misses tears completely** (recall 0.001), and because tears make up most of the damaged area, its overall recall is only 0.27. The classical method finds almost everything, but most of what it flags is not damage (precision 0.10–0.47). This is the gap Part B is designed to close.

### 2. Inpainting (given the true damage mask)

| Method | PSNR | PSNR inside damaged area | SSIM | LPIPS | Time per image |
|---|---|---|---|---|---|
| **Big-LaMa** | **28.11** ± 4.42 | **18.62** ± 4.86 | **0.942** | **0.031** | 0.24 s |
| OpenCV Navier-Stokes | 26.79 ± 3.68 | 17.50 ± 4.02 | 0.929 | 0.073 | 0.01 s |
| OpenCV Telea | 26.67 ± 3.62 | 17.42 ± 3.95 | 0.927 | 0.074 | 0.01 s |
| No inpainting | 16.27 ± 1.93 | 5.98 ± 1.54 | 0.857 | 0.360 | – |

LaMa is best on every metric. Its perceptual error (LPIPS) is less than half that of the classical methods. In absolute terms the damaged areas remain hard: 18.6 dB inside them, because filled-in content can be plausible without being identical to the original.

### 3. Full restoration

Input: damaged, faded, noisy and blurred. Target: the original photo in black-and-white.

| Method | PSNR | PSNR (brightness-matched) | SSIM | LPIPS | Time per image |
|---|---|---|---|---|---|
| Damaged input, no processing | 14.60 ± 1.28 | 15.75 | 0.580 | 0.565 | – |
| Classical pipeline | **17.01** ± 2.61 | **18.93** | 0.545 | 0.523 | – |
| **Rewind AI** | 16.06 ± 1.69 | 17.75 | **0.743** | **0.265** | 1.76 s |
| Rewind without damage repair | 15.34 | 16.95 | 0.672 | 0.499 | 1.16 s |
| Rewind without tone correction | 15.66 | 17.12 | 0.658 | 0.314 | 1.69 s |
| Rewind without face restoration | 16.06 | 17.75 | 0.743 | 0.264 | 1.54 s |
| Rewind without enhancement | 14.92 | 16.61 | 0.615 | 0.456 | 0.74 s |

**What this shows (including the result that does not favour us):**
- **Rewind is far better perceptually.** LPIPS is half the classical pipeline's (0.265 vs 0.523), and SSIM is much higher (0.743 vs 0.545).
- **The classical pipeline has the higher PSNR**: 17.0 vs 16.1 dB, or 18.9 vs 17.8 after brightness matching. This is the well-known *perception–distortion trade-off* (Blau & Michaeli, CVPR 2018). Heavy smoothing scores well on PSNR because blurring averages away errors. GAN-based models (Real-ESRGAN, GFPGAN) instead generate sharp, plausible detail, which looks right but isn't pixel-identical. The sample images make this visible: the classical output is smeared, while Rewind's is sharp. See [sample_0803.jpg](../evaluation/results/sample_0803.jpg).
- **Every step contributes, except faces on this test set.** Removing damage repair nearly doubles LPIPS (0.265 → 0.499). Removing enhancement costs the most SSIM (0.743 → 0.615). DIV2K crops contain almost no faces, so face restoration has no effect here; its benefit was measured in Phase 1 (LPIPS 0.75 → 0.078 on a degraded portrait).
- **Low absolute PSNR for everyone.** Fading destroys the original exposure, and no method can know it exactly. The brightness-matched column removes that effect.

### 4. Colorization

Input: the original in grey. Target: the original colours.

| Method | PSNR | SSIM | LPIPS | Colourfulness |
|---|---|---|---|---|
| Grey (no colour) | **22.82** | **0.921** | 0.225 | 0.0 |
| DDColor tiny (fast) | 22.40 | 0.882 | 0.158 | 44.6 |
| DDColor large (quality) | 22.19 | 0.879 | **0.157** | 46.4 |
| *Original photos* | – | – | – | *44.4* |

Colorization is ill-posed: a grey shirt could truly have been red or blue. A wrong but plausible colour scores worse on PSNR than leaving the photo grey, which is why grey "wins" PSNR and SSIM. Both DDColor models produce realistic colour: LPIPS is 30% better than grey, and colourfulness of 44.6/46.4 matches real photos (44.4). On this test set the large model is not measurably better than the tiny one, so the default "fast" setting is justified.

### Bug found by the evaluation

The sample images showed restored outputs still had a **sepia tint**. The black-and-white detector had classed **0 of 50** noisy sepia photos as black-and-white: film-grain noise puts random colour on single pixels. It now smooths the colour channels before measuring, and recognises **50 of 50**. Only 2 of 50 colour photos are misread, both nearly colourless scenes. A regression test was added, and the end-to-end numbers above were rerun after the fix (old numbers: `results_before_mono_fix.json`).

## Part B — Fine-tuning the damage detector

**Notebook:** [notebooks/finetune_damage_detector.ipynb](../notebooks/finetune_damage_detector.ipynb), built by `notebooks/build_finetune_notebook.py` from the app's own code, so training and the app use identical damage and architecture.

| | |
|---|---|
| Start point | Pretrained BOPBTL weights (keeps what it already knows) |
| Data | DIV2K train 0001–0750, random scale, 256 px crops, random synthetic damage (about 1 in 8 crops left undamaged) |
| Validation | DIV2K train 0751–0800: 400 fixed crops, used to keep the best checkpoint |
| Test | DIV2K valid 0801–0850 (Part A above), never seen in training |
| Training | 2000 iterations, batch 8 × 2 gradient-accumulation steps (effective batch 16), AdamW, learning rate 1e-4 with one-cycle schedule, loss = weighted BCE (positive weight 4) + Dice, bfloat16 mixed precision |
| Hardware | Apple M5 GPU (MPS), 110 min. Script: [notebooks/finetune_local.py](../notebooks/finetune_local.py), same data, model and loss as the notebook |

**How it was run.** The notebook was first run on a Colab T4. It reached validation F1 0.980 after 2000 of the planned 6000 iterations, but slowly: about 20 min per 500 iterations, limited by Colab's 2 CPU cores preparing data. It was stopped there. The runtime was then recycled before the weights could be copied off Colab, so only its training log survives ([finetune_history_colab.json](../evaluation/results/finetune_history_colab.json)). The run was repeated on the Mac with the same settings and 2000 iterations. Two Mac-specific changes were needed:
- PyTorch's reflection padding stalls during training on Apple GPUs. It was replaced, for training only, by an equivalent slicing-based version (checked: identical network output).
- The batch was split into 8 + 8 with gradient accumulation to fit in 16 GB of memory.

The notebook was also smoke-tested on the Mac before any real run (60 iterations on a few local images). That caught one bug, a crop larger than a small rescaled photo, which is fixed. The smoke-test weights were discarded, since they had seen test images.

### Training curve (validation set, threshold 0.4)

| Iteration | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| 0 (pretrained) | – | – | 0.723 | – |
| 500 | 0.935 | 0.978 | 0.956 | 0.915 |
| 1000 | 0.946 | 0.985 | 0.965 | 0.933 |
| 1500 | 0.956 | 0.986 | 0.971 | 0.943 |
| 2000 (kept) | 0.958 | 0.986 | **0.972** | 0.945 |

The Colab run followed almost the same curve (0.723 → 0.945 → 0.965 → 0.976 → 0.980). Threshold check on the best checkpoint: 0.3 → F1 0.969, 0.4 → 0.972, 0.5 → 0.974. The app's threshold of 0.4 is close to the best, so it was left unchanged. Log: [finetune_history.json](../evaluation/results/finetune_history.json).

### Check 1: test set (synthetic damage, 50 unseen photos)

| Detector | Damage | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| Pretrained BOPBTL | scratches | 0.790 | 0.982 | 0.876 | 0.779 |
| Pretrained BOPBTL | dust | 0.700 | 0.946 | 0.805 | 0.673 |
| Pretrained BOPBTL | tear | 0.044 | 0.001 | 0.001 | 0.001 |
| Pretrained BOPBTL | all together | 0.769 | 0.268 | 0.398 | 0.248 |
| **Fine-tuned** | scratches | 0.962 | 0.988 | **0.975** | 0.951 |
| **Fine-tuned** | dust | 0.958 | 0.982 | **0.970** | 0.942 |
| **Fine-tuned** | tear | 0.998 | 1.000 | **0.999** | 0.997 |
| **Fine-tuned** | all together | 0.987 | 0.995 | **0.991** | 0.982 |

On paper the fine-tune wins everywhere: tear recall rises from 0.001 to 1.000, and overall F1 from 0.40 to 0.99. Full table: [results_detect_finetuned.md](../evaluation/results/results_detect_finetuned.md). **But the test damage comes from the same generator as the training damage**, so this only shows the model learned that generator. Check 2 tests whether that carries over to real photos.

### Check 2: real scanned photographs (Phase 4 set)

Percentage of each photo flagged as damage (no ground truth exists, so the overlays were inspected by eye):

| Photo | Pretrained | Fine-tuned |
|---|---|---|
| Bjornson group (heavily damaged) | 8.66% | 0.11% |
| Wallin family (cracks, flaking) | 3.88% | 0.11% |
| Pont Notre-Dame 1888 | 3.58% | 0.19% |
| Amos Strunk 1911 | 1.23% | 0.95% |
| Dandridge McRae | 0.91% | 0.01% |
| Ada Stoddard 1914 | 0.12% | 0.00% |
| 50 clean DIV2K photos (mean, false alarms) | 0.53% | 0.06% |

Looking at the overlays settles it: the fine-tuned detector **misses almost all real damage**. On the Bjornson group photo the pretrained model marks most of the white scratches and flaked emulsion, while the fine-tuned model marks almost nothing. The same holds on the Wallin family photo. See [detectors_bjornson_group_damaged.jpg](../feasibility/real_photos/results/detectors_bjornson_group_damaged.jpg) and [detectors_wallin_family.jpg](../feasibility/real_photos/results/detectors_wallin_family.jpg). Its lower false-alarm rate on clean photos comes from the same cause: it has become very conservative about anything that doesn't look like the synthetic damage.

### Decision: rejected

The rule fixed before training required the fine-tune not to get worse on real scans. It is clearly worse, so **the pretrained detector stays in the app**. The fine-tuned weights are kept outside the app's weights folder (`backend/weights/rejected/`), so the app does not load them. Code and logs remain in the repository for reproducibility.

**Why it happened.** The model overfitted to a narrow synthetic definition of damage: clean, high-contrast strokes, specks and torn edges on sharp modern photos. Real damage looks different: cracked emulsion, soft-edged stains, silvering and texture that blend into the picture. The pretrained BOPBTL detector was trained by its authors on a mix that included real old photos, and it generalises better. This is a known risk of training on synthetic data alone (the "synthetic-to-real gap").

**What would fix it (future work):**
- A small set of real damaged scans with hand-drawn masks, mixed into training and used for validation.
- Richer synthetic damage: soft stains, crack networks, emulsion flaking, and damage applied to already-old-looking photos.
- Regularising toward the pretrained model (lower learning rate, frozen early layers, or distillation), so it gains tears without losing real scratches.
- Choosing the checkpoint on a real-photo validation set rather than a synthetic one.
