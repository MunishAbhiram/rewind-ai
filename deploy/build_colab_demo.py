"""Builds deploy/colab_demo.ipynb: runs the whole Rewind AI app on a free Colab GPU for a live demo.

    python3 deploy/build_colab_demo.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Rewind AI: live demo on a free Colab GPU

Runs the complete app (backend + the built frontend) on Colab's T4 GPU and gives you a link to open it.

**How to run:** *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. The code is fetched from
GitHub (github.com/MunishAbhiram/rewind-ai). To run your own local copy instead, set `USE_ZIP = True` and upload
the zip made by `python3 deploy/package_for_colab.py`.
Setup takes about 5 minutes (model download ≈ 1.3 GB, on Google's network).

**No GPU available?** Colab's free GPU has a daily limit. Choose *Connect without GPU*: the app still works on CPU, just slower (roughly 10–60 s per photo).

**Limits (honest):** the app lives only while this notebook runs. Colab stops idle sessions after about
90 minutes and any session after at most 12 hours. Photos uploaded to the demo are stored on this temporary
machine only and are lost when it stops.
""")

code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
import torch; print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
""")

md("## 1. Get the code")
code("""
import os, zipfile
REPO = "https://github.com/MunishAbhiram/rewind-ai.git"
USE_ZIP = False                                           # True: upload deploy/rewind-ai-code.zip instead
if not os.path.exists("/content/rewind-ai"):
    if USE_ZIP:
        from google.colab import files
        up = files.upload()
        name = next(iter(up))
        zipfile.ZipFile(name).extractall("/content")
        os.remove(name)
    else:
        !git clone -q --depth 1 {REPO} /content/rewind-ai
os.chdir("/content/rewind-ai/backend")
print(sorted(os.listdir(".")))
""")

md("""
## 2. Install and download the models

Colab's own PyTorch (with CUDA) is kept; only the other packages are installed. Each model checkpoint is
downloaded from its official source and its SHA-256 is checked.
""")
code("""
!grep -v -E "^(torch|torchvision)==" requirements.txt > /tmp/req.txt && pip install -q -r /tmp/req.txt
!python scripts/download_weights.py
""")

md("## 3. Start the app")
code("""
import subprocess, time, requests
log = open("/content/server.log", "w")
server = subprocess.Popen(["python", "app.py"], stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True)   # survives "interrupt" on other cells
for _ in range(180):
    try:
        h = requests.get("http://127.0.0.1:5050/api/health", timeout=2).json()
        if h["ready"]:
            break
    except Exception:
        pass
    time.sleep(2)
print("device:", h["device"], "| models ready:", h["ready"])
detector = h["models"]["damage_detector"]
print("damage detector:", detector.get("source", "loads on first use"))
""")

md("""
## 4. Open it

**Private link (recommended):** works only in your own browser while you are signed in to this Google account.
If this cell hangs (it can after Colab reconnects), stop it and run it again; the app keeps running.
""")
code("""
from google.colab.output import eval_js
print("Open:", eval_js("google.colab.kernel.proxyPort(5050)"))
""")

md("""
**Optional public link** (for showing the demo on another device or sharing with an examiner). It uses a free
Cloudflare quick tunnel: **anyone with the link can use the app and see the photos uploaded to it** until you
stop this notebook. Run this cell only if you need it.
""")
code("""
import re, subprocess, time
!wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
!chmod +x /usr/local/bin/cloudflared
tunnel = subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:5050"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          start_new_session=True)
url = None
for line in tunnel.stdout:
    m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", line)
    if m:
        url = m.group(0); break
print("Public link:", url)
""")

md("## 5. If something goes wrong")
code("""
!tail -n 40 /content/server.log
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "deploy/colab_demo.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out.relative_to(ROOT))
