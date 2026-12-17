# Evaluation

`evaluate.py` measures each restoration stage on clean photos that were damaged on purpose, so every score is computed against the true original.

## Test data

The first 50 images (0801–0850) of the **DIV2K validation set** (Agustsson & Timofte, CVPRW 2017; academic research use). They are not in git. To fetch them without downloading the whole 449 MB zip:

```bash
cd backend
.venv/bin/python - <<'EOF'
import io, sys, zipfile; from pathlib import Path
sys.path.insert(0, "scripts"); from download_weights import _RangeFile
D = Path("../data/div2k_valid50"); D.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(io.BufferedReader(_RangeFile("https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"), buffer_size=4 << 20))
for n in sorted(n for n in z.namelist() if n.endswith(".png"))[:50]:
    (D / Path(n).name).write_bytes(z.read(n))
EOF
```

The detector fine-tuning notebook trains on DIV2K **train** (0001–0800), so these images are never seen in training.

## Run

```bash
cd backend
.venv/bin/python ../evaluation/evaluate.py                    # all four tests, about 10 min on an M5
.venv/bin/python ../evaluation/evaluate.py --only detect \
    --detector weights/damage_detector_finetuned.pth          # compare a fine-tuned detector
```

Each photo's damage uses a fixed seed, so repeated runs give the same numbers on the same machine. Results are written to `results/`: JSON with every number, a Markdown table, and sample images.
