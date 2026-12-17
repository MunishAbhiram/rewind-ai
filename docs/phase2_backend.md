# Rewind AI — Phase 2: Backend and Restoration Pipeline

*Status: complete and tested (15 of 15 end-to-end API tests pass with the real models on Apple M5 / MPS).*

## 1. Code layout

| File | What it does |
|---|---|
| `backend/app.py` | Flask app: routes, background worker, startup preload, hourly cleanup |
| `backend/config.py` | All settings in one place (each can be overridden with an environment variable) |
| `backend/pipelines/restore.py` | The step-by-step restoration pipeline, options and progress reporting |
| `backend/models/registry.py` | Loads each model once on first use, keeps it in memory, reports status |
| `backend/models/damage_detector.py` | Microsoft BOPBTL scratch U-Net (switches to the fine-tuned weights automatically once they exist) |
| `backend/models/inpainter.py` | Big-LaMa; changes only masked pixels |
| `backend/models/face_restorer.py` | GFPGAN v1.4 with RetinaFace detection and ParseNet blending |
| `backend/models/enhancer.py` | Real-ESRGAN (x2plus on GPU, general-x4v3 on CPU), tiled for large photos |
| `backend/models/colorizer.py` | DDColor (tiny or large) |
| `backend/utils/image_io.py` | Upload validation, monochrome detection, tensor conversion, tiling |
| `backend/utils/tone.py` | Classical fading and yellowing correction (levels + CLAHE) |
| `backend/utils/storage.py` | Project folders, `meta.json`, history, cleanup |
| `backend/tests/test_api.py` | End-to-end tests |

## 2. Pipeline

```
upload ─► validate ─► detect damage ─► inpaint ─► fix tone ─► restore faces ─► enhance ─► colorize? ─► save
```

| Step | Runs when | Skipped when |
|---|---|---|
| Detect damage | `auto_detect` is on, or a manual mask was sent | both are off |
| Inpaint | the mask covers at least 0.05 % of the photo | no significant damage was found |
| Fix tone | always (can be turned off) | — |
| Restore faces | RetinaFace finds a face (eye distance ≥ 5 px) | no faces are detected |
| Enhance | always (can be turned off); output capped at 4096 px | — |
| Colorize | only when `colorize: true` | not requested |

Rules the pipeline follows:

- **The original is never modified.** The uploaded bytes are stored as `source.<ext>`, and the test suite checks this with a SHA-256 comparison.
- **Unaffected pixels are preserved.** LaMa's output is pasted back only inside the damage mask, with a 1 px feathered edge. A test checks that pixels far from the hole are byte-identical.
- **Black-and-white stays black-and-white** unless colour is requested. Monochrome is detected from midtone colour spread, which works for sepia prints too.
- **Failures are isolated.** If one model fails, that step is marked `failed`, a warning is added, and the pipeline continues with the previous image. The test suite simulates an out-of-memory error to check this.
- **Large photos** are processed at up to 2048 px. Detection and LaMa run at up to 1024 px, and the fill is pasted back at full resolution. Real-ESRGAN runs in 512 px tiles.
- **One job at a time.** A single background worker means two restorations never compete for GPU memory.

### Options (`POST /api/projects/<id>/restore`)

| Option | Default | Values |
|---|---|---|
| `auto_detect` | `true` | bool |
| `inpaint`, `tone`, `faces`, `enhance` | `true` | bool |
| `upscale` | `2` | `1` or `2` |
| `colorize` | `false` | bool |
| `color_model` | `"fast"` | `"fast"` (DDColor tiny) or `"quality"` (DDColor large; optional download) |
| `face_strength` | `1.0` | 0–1 (blends the restored face with the original) |

You can send them as a JSON body, or as multipart with an `options` JSON field plus an optional `mask` image (white = damaged) for manual marking. A retry without `mask` clears any earlier manual mask; add `?keep_mask=1` to keep it.

## 3. API

| Method | Path | Result |
|---|---|---|
| GET | `/api/health` | device, `ready`, the status of every model, queue length, upload limits |
| POST | `/api/projects` | multipart `image` → `201` project (or `400` with a readable reason) |
| GET | `/api/projects?limit=50` | recent projects, newest first |
| GET | `/api/projects/<id>` | the project, with `status` (`uploaded`/`queued`/`processing`/`done`/`failed`), `progress` %, `current_step` and per-step `status`/`detail`/`seconds` |
| POST | `/api/projects/<id>/restore` | `202`, then poll the project; `409` if already running |
| GET | `/api/projects/<id>/images/<kind>` | `original`, `result`, `mask`, `thumb`, `result_thumb`; `?download=1` downloads it as `<name>_restored.png` |
| DELETE | `/api/projects/<id>` | deletes the project's files (`409` while running) |
| DELETE | `/api/projects` | clears the history (running jobs are kept) |

**Upload validation:** jpg/jpeg/png/webp/bmp/tif/tiff only; at most 25 MB; at least 64 px on the shorter side and at most 10 000 px on the longer; at most 50 MP; corrupt or truncated files are rejected; EXIF orientation is applied.

**Housekeeping:** projects older than 72 hours are deleted every hour (`REWIND_RETENTION_HOURS`). Jobs interrupted by a server restart are marked failed with a "please retry" message.

## 4. Measured on the test machine (Apple M5, MPS)

A 512 × 512 sepia portrait with scratches, dust and a tear, sent through the HTTP API with curl:

| Step | Time | Detail |
|---|---|---|
| Detect | 0.20 s | 3.3 % of pixels flagged (the first run after a start takes about 2 s while GPU kernels warm up) |
| Inpaint | 0.23 s | — |
| Tone | < 0.01 s | — |
| Faces | 0.46 s | 1 face |
| Enhance | 0.77 s | Real-ESRGAN x2plus → 1024 × 1024 |
| Colorize (large) | 2.51 s | only when requested |
| **Total** | **3.9 s** without colour, **4.2 s** with | |

Sample input and outputs: `docs/phase2_samples/`.

## 5. Known limitations (carried forward)

- **Tears and stains are not detected automatically** by the pretrained detector (measured in Phase 1). Workaround: the manual mask (tested). Fix: the fine-tuned detector in Phase 5, which `damage_detector.py` picks up automatically from `weights/damage_detector_finetuned.pth`.
- The combination of tone correction and Real-ESRGAN gives a somewhat high-contrast look on some photos. It can be tuned later through `clahe_clip` in `utils/tone.py` or by turning `tone`/`enhance` off per photo.
- Colorizing a photo that already has colour re-colours it. The pipeline allows this but notes it in the step detail.

## 6. Run

```bash
cd rewind-ai/backend
.venv/bin/python app.py                      # http://127.0.0.1:5050
.venv/bin/python -m pytest tests -v          # about 20 s on MPS
```

Quick manual check with curl:

```bash
curl -F "image=@photo.jpg" http://127.0.0.1:5050/api/projects                 # copy the "id"
curl -X POST -H "Content-Type: application/json" -d '{"colorize": true}' \
     http://127.0.0.1:5050/api/projects/<id>/restore
curl http://127.0.0.1:5050/api/projects/<id>                                    # poll until "done"
curl -o restored.png "http://127.0.0.1:5050/api/projects/<id>/images/result"
```
