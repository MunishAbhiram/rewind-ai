# REWIND AI

[![Open the live demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MunishAbhiram/rewind-ai/blob/main/deploy/colab_demo.ipynb)

AI restoration for old photographs: damage detection, inpainting, face restoration, enhancement and optional colorization, all done with pretrained deep-learning models.

**Status:**
- Phase 1 (feasibility) is complete: [docs/phase1_feasibility.md](docs/phase1_feasibility.md).
- Phase 2 (backend and pipeline) is complete: [docs/phase2_backend.md](docs/phase2_backend.md).
- Phase 3 (frontend) is complete: [docs/phase3_frontend.md](docs/phase3_frontend.md).
- Phase 4 (integration, edge cases, real photographs) is complete: [docs/phase4_integration.md](docs/phase4_integration.md).
- Phase 5 (evaluation and detector fine-tuning) is complete: [docs/phase5_evaluation.md](docs/phase5_evaluation.md).
- Phase 6 (deployment) is complete: [docs/phase6_deployment.md](docs/phase6_deployment.md).

**Full academic report:** [docs/project_report.md](docs/project_report.md) (abstract, objectives, architecture diagrams, models, method, results, limitations, conclusion).

| Stage | Model | Licence |
|---|---|---|
| Damage detection | Microsoft BOPBTL scratch U-Net (our fine-tune was tested and rejected, see Phase 5) | MIT |
| Inpainting | Big-LaMa | Apache-2.0 |
| Face restoration | GFPGAN v1.4 + facexlib | Apache-2.0 / MIT |
| Enhancement | Real-ESRGAN x2plus / general-x4v3 | BSD-3 |
| Colorization (optional) | DDColor | Apache-2.0 |

## Quick start (one command each)

```bash
./setup.sh        # once: Python env, model weights (~1.3 GB, checksums verified), frontend build
./run.sh          # open http://127.0.0.1:5050
```

Needs `uv` (`brew install uv`) and Node.js 20+ (`brew install node`). For a live demo on a free Colab GPU, click the *Open in Colab* button above, then *Runtime → Run all* with a T4 GPU (details: [docs/phase6_deployment.md](docs/phase6_deployment.md)).

## Setup step by step (backend, Python 3.11)

```bash
brew install uv                      # or: pipx install uv
cd backend
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download_weights.py
```

## Run the backend

```bash
cd backend
.venv/bin/python app.py                       # API on http://127.0.0.1:5050
.venv/bin/python -m pytest tests -v           # 46 end-to-end and edge-case tests with the real models
```

## Run the frontend

```bash
cd frontend
npm install
npm run dev                                   # http://localhost:5173
```

## Verify the models

```bash
cd backend
.venv/bin/python ../feasibility/test_models.py --device mps   # Apple GPU; use cpu or cuda elsewhere
```

## Layout

```
backend/   models/ (wrappers), pipelines/, utils/, scripts/, weights/ (git-ignored)
frontend/  React + TypeScript + Vite + Tailwind
feasibility/  model test harness and measured results
notebooks/    damage-detector fine-tuning (Colab)
evaluation/   benchmark script and measured results
deploy/       Colab GPU demo notebook and code packager
docs/         reports and architecture
```

Model weights and user photos are git-ignored.
