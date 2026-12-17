"""Packs the app's code (no environments, photos or public weights) into one zip for the Colab demo.

    python3 deploy/package_for_colab.py            # -> deploy/rewind-ai-code.zip

The built frontend (frontend/dist) is included, so Colab needs no Node.js. Public model weights are
downloaded on Colab from their official sources; the fine-tuned detector, which exists only on this
machine, is included if present (≈150 MB) unless --no-finetuned is given.
"""
import argparse
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "rewind-ai-code.zip"
SKIP_DIRS = {".venv", "node_modules", "__pycache__", "data", ".pytest_cache", "uploads", "outputs", "weights",
             "real_photos", "results", "deploy"}
SKIP_FILES = {".DS_Store"}
SKIP_SUFFIXES = {".pth", ".pt", ".ckpt", ".bin", ".zip", ".pyc"}


def wanted(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if rel.parts[0] in ("deploy",):
        return False
    if any(part in SKIP_DIRS for part in rel.parts[:-1]):
        # keep evaluation/results (small json/md), skip feasibility results and photos
        if not (rel.parts[0] == "evaluation" and "results" in rel.parts and p.suffix in (".json", ".md")):
            return False
    return p.name not in SKIP_FILES and p.suffix not in SKIP_SUFFIXES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-finetuned", action="store_true", help="leave out the fine-tuned detector weights")
    args = ap.parse_args()

    if not (ROOT / "frontend/dist/index.html").exists():
        subprocess.run(["npm", "run", "build"], cwd=ROOT / "frontend", check=True)

    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and wanted(p))
    ft = ROOT / "backend/weights/damage_detector_finetuned.pth"
    if ft.exists() and not args.no_finetuned:
        files.append(ft)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path("rewind-ai") / f.relative_to(ROOT))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB"
          f"{' (includes fine-tuned detector)' if ft in files else ''}")


if __name__ == "__main__":
    main()
