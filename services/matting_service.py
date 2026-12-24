"""Hair-accurate person cut-out for the document photo, as a small service of its own.

BEN2 finds the person, ViTMatte refines the border down to single hairs. Together they
need about 4 GB for half a minute, which the API container does not have: hence a separate
container with its own memory cap. The server itself is plain stdlib and stays tiny; each
model runs in a child process that gives all its memory back when it exits.

    POST /matte   body: PNG of the head and shoulders   answer: 8-bit grayscale PNG, the alpha

Run by path (python services/matting_service.py), so that nothing of the API gets imported.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("MATTING_PORT", "8090"))
THREADS = int(os.environ.get("MATTING_THREADS", "8"))
MODELS = Path(os.environ.get("MATTING_MODELS", "/models/matting"))
# The peak is 3.9 GB. Below this the host would run into earlyoom, which may pick the API instead of us.
MIN_FREE_MB = int(os.environ.get("MATTING_MIN_FREE_MB", "6500"))
STAGE_TIMEOUT = 60  # seconds for one model
MAX_BODY = 80 * 1024 * 1024

HF = "https://huggingface.co"
BEN2 = f"{HF}/PramaLLC/BEN2/resolve/e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f"
VITMATTE = f"{HF}/hustvl/vitmatte-small-distinctions-646/resolve/6a0e75d7214b01f4d1163ede0f15b23afbbd480b"
# file -> (source pinned to a revision, sha256)
FILES = {
    "ben2.onnx": (f"{BEN2}/BEN2_Base.onnx",
                  "22cea62108ff53b7ccc20f7a008bf30494228d84b1687f29ecbe76936a998101"),
    "vitmatte/config.json": (f"{VITMATTE}/config.json",
                             "ae1006f5a83227048b563b2e60709d4203e432b2276949ebef41a8cfeeeaf45f"),
    "vitmatte/model.safetensors": (f"{VITMATTE}/model.safetensors",
                                   "7bbe217ec9d6945679b6191ccd071006a3975675326312df1ecb5518488049a8"),
}

_job = threading.Lock()  # one photo at a time: two would not fit into the memory cap
_ready = threading.Event()


def log(text):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), text, flush=True)


# ------------------------------------------------------------------ the server


def fetch_models():
    """Download what is missing, keep only files with the right checksum. Retries until done."""
    while True:
        try:
            for name, (url, sha) in FILES.items():
                path = MODELS / name
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                log(f"downloading {name}")
                part, digest = path.with_name(path.name + ".part"), hashlib.sha256()
                with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as out:
                    while chunk := source.read(1 << 20):
                        digest.update(chunk)
                        out.write(chunk)
                if digest.hexdigest() != sha:
                    part.unlink()
                    raise RuntimeError(f"{name}: wrong checksum")
                part.replace(path)
            _ready.set()
            log("models are ready")
            return
        except Exception as e:
            log(f"models are not ready: {e!r}, next try in a minute")
            time.sleep(60)


def free_mb():
    """Memory the host can still give out; a container sees the host's figure."""
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def stage(name, folder):
    start = time.time()
    done = subprocess.run([sys.executable, __file__, name, folder], timeout=STAGE_TIMEOUT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if done.returncode:
        log(f"{name} exit {done.returncode}: {done.stderr[-600:]}")
        raise RuntimeError(f"{name} failed" + (", out of memory" if done.returncode == -9 else ""))
    return f"{name} {time.time() - start:.1f}s"


class Handler(BaseHTTPRequestHandler):
    def answer(self, status, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self.answer(404, {"error": "not found"})
        self.answer(200, {"ready": _ready.is_set(), "free_mb": free_mb()})

    def do_POST(self):
        if self.path != "/matte":
            return self.answer(404, {"error": "not found"})
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BODY:
            return self.answer(413, {"error": "bad size"})
        body = self.rfile.read(size)
        if not _ready.is_set():
            return self.answer(503, {"error": "models are still being downloaded"})
        if not _job.acquire(timeout=5):
            return self.answer(503, {"error": "busy with another photo"})
        try:
            free = free_mb()
            if free < MIN_FREE_MB:
                log(f"refused: {free} MB free")
                return self.answer(503, {"error": f"the server is short of memory ({free} MB free)"})
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder) / "in.png").write_bytes(body)
                log(", ".join([stage("ben2", folder), stage("vitmatte", folder)]))
                result = (Path(folder) / "out.png").read_bytes()
            self.answer(200, result, "image/png")
        except (BrokenPipeError, ConnectionResetError):
            log("the client has gone")
        except Exception as e:
            log(f"failed: {e!r}")
            self.answer(500, {"error": str(e)[:200]})
        finally:
            _job.release()

    def log_message(self, *args):
        pass


# ------------------------------------------------------------------ the models


def prepare(rgb, size, mean, std):
    import cv2
    import numpy as np
    x = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return ((x - np.array(mean, np.float32)) / np.array(std, np.float32)).transpose(2, 0, 1)[None].astype(np.float32)


def run_ben2(folder):
    """Who is the person: a clean mask, but without flyaway hair."""
    import cv2
    import numpy as np
    import onnxruntime as ort
    rgb = cv2.imread(f"{folder}/in.png")[:, :, ::-1]
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(str(MODELS / "ben2.onnx"), options, providers=["CPUExecutionProvider"])
    x = prepare(rgb, (1024, 1024), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    mask = session.run(None, {session.get_inputs()[0].name: x})[0][0, 0].astype(np.float32)  # the model answers in float16
    # Stretched to 0..1, as BEN2's own code does
    np.save(f"{folder}/mask.npy", (mask - mask.min()) / (mask.max() - mask.min() + 1e-8))


def run_vitmatte(folder):
    """How transparent the border is: solves only the band around the mask's edge."""
    import cv2
    import numpy as np
    import torch
    from transformers import VitMatteForImageMatting
    torch.set_num_threads(THREADS)
    rgb = cv2.imread(f"{folder}/in.png")[:, :, ::-1]
    # Attention grows with the square of the area; about 1100 px is still above the finished photo
    scale = min(1.0, 1100 / max(rgb.shape[:2]))
    size = tuple(max(32, int(v * scale) // 32 * 32) for v in rgb.shape[1::-1])
    mask = cv2.resize(np.load(f"{folder}/mask.npy"), size, interpolation=cv2.INTER_LINEAR)

    def disk(d):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))

    reach = max(3, size[1] // 22)  # flyaway hair stands about this far from the head
    sure = cv2.erode((mask > 0.95).astype(np.uint8), disk(reach)) > 0
    maybe = cv2.dilate((mask > 0.05).astype(np.uint8), disk(reach * 2)) > 0
    trimap = np.where(sure, 1.0, np.where(maybe, 0.5, 0.0)).astype(np.float32)
    x = np.concatenate([prepare(rgb, size, (0.5,) * 3, (0.5,) * 3), trimap[None, None]], 1)
    model = VitMatteForImageMatting.from_pretrained(str(MODELS / "vitmatte"), local_files_only=True).eval()
    with torch.inference_mode():
        alpha = model(pixel_values=torch.from_numpy(x)).alphas[0, 0].numpy()
    alpha = np.where(sure, 1.0, np.where(maybe, alpha, 0.0)).astype(np.float32)
    alpha = cv2.resize(alpha, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(f"{folder}/out.png", (np.clip(alpha, 0, 1) * 255).round().astype(np.uint8))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        {"ben2": run_ben2, "vitmatte": run_vitmatte}[sys.argv[1]](sys.argv[2])
    else:
        threading.Thread(target=fetch_models, daemon=True).start()
        log(f"listening on {PORT}")
        ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
