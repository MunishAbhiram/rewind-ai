"""Rewind AI - Flask REST API.

    cd rewind-ai/backend
    .venv/bin/python app.py                 # http://127.0.0.1:5050

Endpoints (all JSON unless noted):
    GET    /api/health                         backend, device and model status
    POST   /api/projects                       upload a photo (multipart field "image") -> project
    GET    /api/projects                       recent projects, newest first
    GET    /api/projects/<id>                  one project, including restoration progress
    POST   /api/projects/<id>/restore          start restoring (JSON options, or multipart with
                                               "options" JSON + optional "mask" image); also used to retry
    GET    /api/projects/<id>/images/<kind>    original | result | mask | thumb | result_thumb  (image file)
                                               add ?download=1 to download
    DELETE /api/projects/<id>                  delete one project and its files
    DELETE /api/projects                       delete all history
"""
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import config
from models.registry import Registry
from pipelines import restore
from utils import storage
from utils.image_io import ValidationError, read_image, validate_and_decode, write_png, write_thumb

IMAGE_FILES = {
    "original": ("uploads", "original.png", "image/png"),
    "thumb": ("uploads", "thumb.jpg", "image/jpeg"),
    "result": ("outputs", "result.png", "image/png"),
    "result_thumb": ("outputs", "result_thumb.jpg", "image/jpeg"),
    "mask": ("outputs", "mask.png", "image/png"),
}


def create_app(start_background=True) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = (config.MAX_UPLOAD_MB + 5) * 1024 * 1024
    # allow_private_network: lets the hosted website (public, https) reach this server on the
    # user's own computer; browsers ask permission for that and only the origins above get it.
    CORS(app, resources={r"/api/*": {"origins": config.CORS_ORIGINS}}, allow_private_network=True)

    storage.init_dirs()
    storage.recover_interrupted()
    registry = Registry()
    # one worker: restorations run one at a time, so GPU memory is never shared between two jobs
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="restore")
    app.extensions["rewind"] = {"registry": registry, "executor": executor}

    if start_background:
        if config.PRELOAD_MODELS:
            threading.Thread(target=registry.preload, daemon=True, name="preload").start()

        def cleanup_loop():
            while True:
                try:
                    n = storage.cleanup_expired()
                    if n:
                        app.logger.info("cleanup removed %d expired project(s)", n)
                except Exception:
                    traceback.print_exc()
                time.sleep(config.CLEANUP_INTERVAL_MIN * 60)

        threading.Thread(target=cleanup_loop, daemon=True, name="cleanup").start()

    # ---------------------------------------------------------------- helpers
    def error(status, message, **extra):
        return jsonify({"error": message, **extra}), status

    def get_project(pid):
        meta = storage.load_meta(pid)
        if meta is None:
            return None, error(404, "Project not found.")
        return meta, None

    def run_job(pid, options):
        try:
            restore.run(pid, options, registry)
        except Exception as e:
            traceback.print_exc()
            storage.update_meta(pid, status="failed", current_step=None, error=f"Restoration failed: {e}")
        finally:
            if registry.device.type == "mps":
                torch.mps.empty_cache()
            elif registry.device.type == "cuda":
                torch.cuda.empty_cache()

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error(413, f"File is larger than {config.MAX_UPLOAD_MB} MB.")

    @app.errorhandler(HTTPException)
    def http_error(e):
        return error(e.code, e.description)

    # ---------------------------------------------------------------- routes
    @app.get("/api/health")
    def health():
        models = registry.status()
        required = ["damage_detector", "inpainter", "face_restorer", registry.enhancer_name(), "colorizer_fast"]
        return jsonify({
            "status": "ok",
            "device": registry.device.type,
            "torch": torch.__version__,
            "ready": all(models[n]["weights_present"] for n in required),
            "required": required,
            "models": models,
            "queue": executor._work_queue.qsize(),
            "limits": {"max_upload_mb": config.MAX_UPLOAD_MB, "allowed_extensions": sorted(config.ALLOWED_EXTENSIONS),
                       "min_side": config.MIN_SIDE, "max_side": config.MAX_SIDE},
        })

    @app.post("/api/projects")
    def upload():
        f = request.files.get("image")
        if f is None:
            return error(400, "Send the photo as multipart form field 'image'.")
        data = f.read()
        try:
            bgr, info = validate_and_decode(data, f.filename)
        except ValidationError as e:
            return error(400, str(e))
        pid = storage.new_id()
        d = storage.upload_dir(pid)
        d.mkdir(parents=True)
        ext = Path(f.filename).suffix.lower()
        (d / f"source{ext}").write_bytes(data)               # untouched original
        write_png(d / "original.png", bgr)
        write_thumb(d / "thumb.jpg", bgr)
        meta = {"id": pid, "filename": Path(f.filename).name[:200], "created_at": time.time(), "status": "uploaded",
                "info": info, "options": None, "steps": [], "progress": 0, "result": None, "error": None,
                "warnings": []}
        storage.save_meta(pid, meta)
        return jsonify(storage.load_meta(pid)), 201

    @app.get("/api/projects")
    def list_projects():
        limit = request.args.get("limit", default=50, type=int)
        return jsonify({"projects": storage.list_projects()[:max(1, min(limit, 500))]})

    @app.get("/api/projects/<pid>")
    def project(pid):
        meta, err = get_project(pid)
        return err or jsonify(meta)

    @app.post("/api/projects/<pid>/restore")
    def start_restore(pid):
        meta, err = get_project(pid)
        if err:
            return err
        if meta["status"] in ("queued", "processing"):
            return error(409, "This photo is already being restored.")
        try:
            if request.is_json:
                raw = request.get_json(silent=True) or {}
            else:
                raw = json.loads(request.form.get("options") or "{}")
            if not isinstance(raw, dict):
                raise ValueError("options must be a JSON object")
            options = restore.Options.parse(raw)
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return error(400, f"Invalid options: {e}")

        manual = storage.upload_dir(pid) / "manual_mask.png"
        mask_file = request.files.get("mask")
        if mask_file is not None:
            try:
                m, _ = validate_and_decode(mask_file.read(), mask_file.filename or "mask.png")
            except ValidationError as e:
                return error(400, f"Invalid mask: {e}")
            write_png(manual, m)
        elif request.args.get("keep_mask") != "1" and manual.exists():
            manual.unlink()                                   # a retry without a mask clears the old one

        # clear the previous result so a retry never shows stale output
        for name in ("result.png", "result_thumb.jpg", "mask.png"):
            (storage.output_dir(pid) / name).unlink(missing_ok=True)
        steps = [{"key": k, "label": label, "status": "pending", "detail": None, "seconds": None}
                 for k, label in restore.STEPS]
        meta = storage.update_meta(pid, status="queued", options=asdict(options), steps=steps, progress=0,
                                   result=None, error=None, warnings=[], failed_steps=[], current_step=None)
        executor.submit(run_job, pid, options)
        return jsonify(meta), 202

    @app.get("/api/projects/<pid>/images/<kind>")
    def image(pid, kind):
        if kind not in IMAGE_FILES:
            return error(404, f"Unknown image kind. Use one of: {', '.join(IMAGE_FILES)}.")
        meta, err = get_project(pid)
        if err:
            return err
        where, name, mime = IMAGE_FILES[kind]
        base = storage.upload_dir(pid) if where == "uploads" else storage.output_dir(pid)
        path = base / name
        if not path.exists():
            return error(404, f"No {kind} image yet.")
        stem = Path(meta["filename"]).stem or "photo"
        download = request.args.get("download") == "1"
        return send_file(path, mimetype=mime, as_attachment=download,
                         download_name=f"{stem}_{'restored' if kind == 'result' else kind}{path.suffix}",
                         max_age=0)

    @app.delete("/api/projects/<pid>")
    def delete(pid):
        meta, err = get_project(pid)
        if err:
            return err
        if meta["status"] in ("queued", "processing"):
            return error(409, "Wait for the restoration to finish before deleting.")
        storage.delete_project(pid)
        return jsonify({"deleted": pid})

    @app.delete("/api/projects")
    def delete_all():
        busy = [m["id"] for m in storage.list_projects() if m.get("status") in ("queued", "processing")]
        removed = [m["id"] for m in storage.list_projects() if m["id"] not in busy and storage.delete_project(m["id"])]
        return jsonify({"deleted": len(removed), "kept_running": busy})

    # ---------------------------------------------------------------- built frontend (optional)
    # After `npm run build`, the API also serves the app itself, so one server and one URL run everything
    # (used by run.sh and the Colab demo). In development, Vite on :5173 serves the frontend instead.
    dist = config.FRONTEND_DIST.resolve()
    if (dist / "index.html").exists():
        @app.get("/")
        @app.get("/<path:path>")
        def frontend(path="index.html"):
            if path.startswith("api/"):
                return error(404, "Unknown API endpoint.")
            f = (dist / path).resolve()
            if f.is_relative_to(dist) and f.is_file():
                return send_file(f, max_age=0 if f.name == "index.html" else 3600)
            return send_file(dist / "index.html", max_age=0)    # single-page app: unknown paths load the app

    return app


if __name__ == "__main__":
    app = create_app()
    reg = app.extensions["rewind"]["registry"]
    print(f"Rewind AI backend on http://{config.HOST}:{config.PORT}  (device: {reg.device.type})")
    app.run(host=config.HOST, port=config.PORT, threaded=True, use_reloader=False)
