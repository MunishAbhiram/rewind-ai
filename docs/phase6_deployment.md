# Rewind AI — Phase 6: Deployment

*Status: complete. Local one-server mode is built and tested. The Colab GPU demo notebook is written; see section 3 for what was verified.*

## 1. What "deployment" means for this project

The restoration models need **3–6 GB of RAM** and ideally a GPU (measured in Phase 1). Free hosting cannot run them:

- Render's free tier has 512 MB.
- Hugging Face compute Spaces now need a paid plan.
- Netlify, Vercel and GitHub Pages serve static files only.

So, as the project brief asks, Rewind AI does **not** promise permanent free cloud hosting. It offers:

| Mode | For | Cost | Lifetime |
|---|---|---|---|
| **Local, one server** | Everyday use and the main demo | Free | Permanent |
| **Colab GPU demo** | A live demo from any computer, or sharing a link with an examiner | Free | While the notebook runs (Colab stops idle sessions after about 90 min, and every session after at most 12 h) |
| Development | Changing the code | Free | — |

## 2. Local, one server

The backend now also serves the built frontend, so one process and one address run everything.

```bash
cd rewind-ai
./setup.sh      # once: Python 3.11 env (uv), model weights (~1.3 GB, SHA-256 checked), frontend build
./run.sh        # then open http://127.0.0.1:5050
```

Requirements: macOS or Linux, `uv` (`brew install uv`), and Node.js 20+ (`brew install node`). The app uses the Apple GPU (MPS) or an NVIDIA GPU automatically, and falls back to the CPU.

How it works:

- `backend/app.py` serves `frontend/dist/` when that folder exists. Unknown paths load the single-page app.
- `/api/...` paths are never shadowed by the frontend.
- Paths that try to leave `dist/` (for example `/../backend/config.py`) only ever return the app page. This is tested.
- The folder is set by `REWIND_FRONTEND_DIST`.

Settings (all optional environment variables, see `backend/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `REWIND_PORT` | 5050 | Port (5000 is taken by AirPlay on macOS) |
| `REWIND_HOST` | 127.0.0.1 | Set `0.0.0.0` to allow other devices on your network (no login; only on a trusted network) |
| `REWIND_DEVICE` | auto | `cuda`, `mps` or `cpu` |
| `REWIND_RETENTION_HOURS` | 72 | Uploaded photos and results are deleted after this |

## 3. Live demo on a free Colab GPU

Files: `deploy/package_for_colab.py`, `deploy/colab_demo.ipynb` (built by `deploy/build_colab_demo.py`).

1. Open the notebook straight from GitHub: [Open in Colab](https://colab.research.google.com/github/MunishAbhiram/rewind-ai/blob/main/deploy/colab_demo.ipynb).
2. Choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. The notebook clones the code from GitHub (about 10 MB, including the built frontend).

To demo a local copy that isn't on GitHub yet, run `python3 deploy/package_for_colab.py` on the Mac, set `USE_ZIP = True` in the notebook, and upload the zip when asked.

The notebook then:

- installs the packages, keeping Colab's own CUDA PyTorch;
- downloads and verifies the public weights;
- starts the app;
- prints a **private link**, which works only in your own signed-in browser.

An optional cell adds a **public link** through a free Cloudflare quick tunnel, which needs no account. Anyone with that link can use the app and see the photos uploaded to it, until the notebook stops. Use it only for the demo itself.

## 4. Static frontend elsewhere (optional, not recommended)

`frontend/` can be built for any static host with `VITE_API_URL=https://<backend> npm run build`. It would still need the backend running somewhere reachable. A Colab tunnel address changes every session, so this adds a step without removing the need for the backend. Serving both from one place (sections 2 and 3) is simpler.

## 5. Security notes

- **No login.** Rewind is a single-user tool. By default it listens only on `127.0.0.1`, so other machines cannot reach it.
- **Uploads are checked:** type, size and integrity. File names are sanitised.
- **Files expire.** Projects are deleted automatically after 72 hours.
- **Kept out of git:** model weights, uploads, outputs and datasets (see `.gitignore`).
