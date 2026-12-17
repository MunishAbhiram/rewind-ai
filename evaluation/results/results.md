# Evaluation results

50 DIV2K validation photos (0801–0850), centre-cropped to 512×512, device `mps`, run 2026-12-16. Mean ± standard deviation over images. PSNR/SSIM: higher is better. LPIPS: lower is better.

## 1. Damage detection (pixel level, pooled over all images)

| Detector | Damage | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| pretrained (Microsoft BOPBTL) | scratches | 0.790 | 0.982 | 0.876 | 0.779 |
| pretrained (Microsoft BOPBTL) | dust | 0.700 | 0.946 | 0.805 | 0.673 |
| pretrained (Microsoft BOPBTL) | tear | 0.044 | 0.001 | 0.001 | 0.001 |
| pretrained (Microsoft BOPBTL) | all | 0.769 | 0.268 | 0.398 | 0.248 |
| classical (top-hat) | scratches | 0.135 | 0.974 | 0.237 | 0.134 |
| classical (top-hat) | dust | 0.104 | 0.916 | 0.186 | 0.103 |
| classical (top-hat) | tear | 0.451 | 1.000 | 0.622 | 0.451 |
| classical (top-hat) | all | 0.465 | 0.986 | 0.632 | 0.462 |

## 2. Inpainting with the true damage mask

| Method | PSNR | PSNR in damaged area | SSIM | LPIPS | s / image |
|---|---|---|---|---|---|
| Big-LaMa | 28.11 ± 4.42 | 18.62 ± 4.86 | 0.942 ± 0.024 | 0.031 ± 0.013 | 0.242 |
| OpenCV Telea | 26.67 ± 3.62 | 17.42 ± 3.95 | 0.927 ± 0.026 | 0.074 ± 0.025 | 0.011 |
| OpenCV Navier-Stokes | 26.79 ± 3.68 | 17.50 ± 4.02 | 0.929 ± 0.026 | 0.073 ± 0.025 | 0.011 |
| no inpainting | 16.27 ± 1.93 | 5.98 ± 1.54 | 0.857 ± 0.025 | 0.360 ± 0.094 | 0.000 |

## 3. Full restoration (damaged, faded, noisy, blurred → original B&W)

| Method | PSNR | PSNR (brightness-matched) | SSIM | LPIPS | s / image |
|---|---|---|---|---|---|
| damaged input (no processing) | 14.60 ± 1.28 | 15.75 ± 1.26 | 0.580 ± 0.061 | 0.565 ± 0.075 | – |
| classical pipeline | 17.01 ± 2.61 | 18.93 ± 2.72 | 0.545 ± 0.123 | 0.523 ± 0.098 | – |
| Rewind AI (full) | 16.06 ± 1.69 | 17.75 ± 1.67 | 0.743 ± 0.067 | 0.265 ± 0.035 | 1.76 |
|   without damage repair | 15.34 ± 1.61 | 16.95 ± 1.52 | 0.672 ± 0.070 | 0.499 ± 0.056 | 1.16 |
|   without tone correction | 15.66 ± 1.63 | 17.12 ± 1.91 | 0.658 ± 0.079 | 0.314 ± 0.043 | 1.69 |
|   without face restoration | 16.06 ± 1.69 | 17.75 ± 1.67 | 0.743 ± 0.067 | 0.264 ± 0.035 | 1.54 |
|   without enhancement | 14.92 ± 1.23 | 16.61 ± 1.37 | 0.615 ± 0.081 | 0.456 ± 0.103 | 0.74 |

## 4. Colorization (grayscale → original colours)

| Method | PSNR | SSIM | LPIPS | Colourfulness |
|---|---|---|---|---|
| DDColor tiny (fast) | 22.40 ± 3.54 | 0.882 ± 0.083 | 0.158 ± 0.066 | 44.6 ± 19.6 |
| grayscale (no colour) | 22.82 ± 4.92 | 0.921 ± 0.066 | 0.225 ± 0.099 | 0.0 ± 0.0 |
| DDColor large (quality) | 22.19 ± 3.31 | 0.879 ± 0.075 | 0.157 ± 0.064 | 46.4 ± 17.5 |
| ground truth | – | – | – | 44.4 ± 23.5 |
