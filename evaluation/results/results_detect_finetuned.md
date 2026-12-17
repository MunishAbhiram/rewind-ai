# Evaluation results

50 DIV2K validation photos (0801–0850), centre-cropped to 512×512, device `mps`, run 2026-12-17. Mean ± standard deviation over images. PSNR/SSIM: higher is better. LPIPS: lower is better.

## 1. Damage detection (pixel level, pooled over all images)

| Detector | Damage | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| pretrained (Microsoft BOPBTL) | scratches | 0.790 | 0.982 | 0.876 | 0.779 |
| pretrained (Microsoft BOPBTL) | dust | 0.700 | 0.946 | 0.805 | 0.673 |
| pretrained (Microsoft BOPBTL) | tear | 0.044 | 0.001 | 0.001 | 0.001 |
| pretrained (Microsoft BOPBTL) | all | 0.769 | 0.268 | 0.398 | 0.248 |
| fine-tuned (damage_detector_finetuned.pth) | scratches | 0.962 | 0.988 | 0.975 | 0.951 |
| fine-tuned (damage_detector_finetuned.pth) | dust | 0.958 | 0.982 | 0.970 | 0.942 |
| fine-tuned (damage_detector_finetuned.pth) | tear | 0.998 | 1.000 | 0.999 | 0.997 |
| fine-tuned (damage_detector_finetuned.pth) | all | 0.987 | 0.995 | 0.991 | 0.982 |
| classical (top-hat) | scratches | 0.135 | 0.974 | 0.237 | 0.134 |
| classical (top-hat) | dust | 0.104 | 0.916 | 0.186 | 0.103 |
| classical (top-hat) | tear | 0.451 | 1.000 | 0.622 | 0.451 |
| classical (top-hat) | all | 0.465 | 0.986 | 0.632 | 0.462 |
