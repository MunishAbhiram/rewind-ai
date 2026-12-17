"""All tunable settings in one place. Each can be overridden with an environment variable."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _env(name, default, cast=str):
    v = os.getenv(name)
    return default if v is None or v == "" else cast(v)


# folders
WEIGHTS_DIR = Path(_env("REWIND_WEIGHTS_DIR", BASE_DIR / "weights"))
UPLOADS_DIR = Path(_env("REWIND_UPLOADS_DIR", BASE_DIR / "uploads"))
OUTPUTS_DIR = Path(_env("REWIND_OUTPUTS_DIR", BASE_DIR / "outputs"))
FRONTEND_DIST = Path(_env("REWIND_FRONTEND_DIST", BASE_DIR.parent / "frontend" / "dist"))   # served if built

# server
HOST = _env("REWIND_HOST", "127.0.0.1")
PORT = _env("REWIND_PORT", 5050, int)          # 5000 is taken by AirPlay on macOS
# Websites allowed to call this server from a browser: local pages, plus the hosted Rewind AI
# website on Render (a public page talking to this computer's server). Comma-separated to override.
CORS_ORIGINS = [o.strip() for o in _env(
    "REWIND_CORS_ORIGINS",
    r"http://localhost(:\d+)?,http://127\.0\.0\.1(:\d+)?,https://rewind-ai[a-z0-9-]*\.onrender\.com").split(",")]
PRELOAD_MODELS = _env("REWIND_PRELOAD", "1") == "1"
DEVICE = _env("REWIND_DEVICE", "auto")          # auto | cuda | mps | cpu

# upload validation
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_MB = _env("REWIND_MAX_UPLOAD_MB", 25, int)
MIN_SIDE = 64
MAX_SIDE = 10000
MAX_PIXELS = 50_000_000

# processing resolution limits (the untouched original is always kept)
WORK_MAX_SIDE = _env("REWIND_WORK_MAX_SIDE", 2048, int)     # larger uploads are downscaled for processing
DETECT_MAX_SIDE = 1024
INPAINT_MAX_SIDE = 1024
OUTPUT_MAX_SIDE = _env("REWIND_OUTPUT_MAX_SIDE", 4096, int)
SR_TILE = 512

# damage detection
DAMAGE_THRESHOLD = 0.4                  # official BOPBTL threshold
MIN_DAMAGE_FRACTION = 0.0005            # below this share of pixels, inpainting is skipped
FINETUNED_DETECTOR = "damage_detector_finetuned.pth"   # produced in Phase 5; used automatically if present

# housekeeping
RETENTION_HOURS = _env("REWIND_RETENTION_HOURS", 72.0, float)
CLEANUP_INTERVAL_MIN = 60
