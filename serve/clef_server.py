"""Clef decision model behind the Jev/SystemOne `/v1/systemone` wire format.

Runs inside the vLLM nightly container (serve/clef.sh): the backbone as a pooling model on
NVFP4/FP8/BF16 kernels, Clef's joint head on top in the same process (repo-managed
serve/clef_vllm.py). One decision at a time — the engine is not thread-safe and the Spark
is a batch-1 box anyway.

Routes: POST /v1/systemone (and /v1/decisions), GET /health.
Env: CLEF_PATH (/model), CLEF_PORT (11437), CLEF_MAX_LEN (8192), CLEF_KV_BYTES (2 GiB),
CLEF_UTIL (0.35 — only the vLLM startup check; KV is sized by CLEF_KV_BYTES),
CLEF_MAX_IMAGES (3), CLEF_MM_CACHE_GB (0.5), CLEF_TIMING (0).
"""
import base64
from collections import OrderedDict
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

PATH = os.environ.get("CLEF_PATH", "/model")
# Prefer repo-managed clef_vllm.py (sibling of this file) over the model dir's copy.
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if PATH not in sys.path:
    sys.path.append(PATH)
from clef_vllm import ClefVLLM  # noqa: E402

MAX_BODY = 16 << 20
IMAGE_CACHE_MAX = 16
MAX_LEN = int(os.environ.get("CLEF_MAX_LEN", 8192))
COLLECT_TIMING = os.environ.get("CLEF_TIMING", "0") == "1"
MODEL_NAME = os.environ.get("CLEF_MODEL_NAME") or Path(PATH).name

log = logging.getLogger("clef")
lock = threading.Lock()
_img_cache_lock = threading.Lock()
_img_cache: OrderedDict[str, Image.Image] = OrderedDict()
clef = None


def _decode_images(raw_images: list[str]) -> tuple[list[Image.Image], list[str]]:
    """Decode base64 JPEG/PNG strings to RGB PIL images with LRU caching + stable UUIDs."""
    imgs: list[Image.Image] = []
    uuids: list[str] = []
    for item in raw_images:
        b64_str = item.split(",", 1)[-1]
        uid = hashlib.blake2b(b64_str.encode("ascii"), digest_size=16).hexdigest()
        with _img_cache_lock:
            cached = _img_cache.get(uid)
            if cached is not None:
                _img_cache.move_to_end(uid)
        if cached is None:
            img = Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")
            with _img_cache_lock:
                _img_cache[uid] = img
                if len(_img_cache) > IMAGE_CACHE_MAX:
                    _img_cache.popitem(last=False)
            cached = img
        imgs.append(cached)
        uuids.append(uid)
    return imgs, uuids


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        # Avoid 40ms Linux delayed-ACK stalls on persistent HTTP/1.1 connections.
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200 if clef else 503, {"ok": clef is not None, "model": MODEL_NAME})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/systemone", "/v1/decisions"):
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            return self._send(413, {"error": "body size"})
        try:
            t_req = time.perf_counter()
            req = json.loads(self.rfile.read(n))
            # Images travel as base64 JPEG/PNG strings (a data: URL prefix is accepted);
            # Clef's encoder wants PIL images + stable UUIDs for vLLM's encoder/processor cache.
            if req.get("images"):
                imgs, uuids = _decode_images(req["images"])
                req["images"] = imgs
                req["_image_uuids"] = uuids
            t0 = time.perf_counter()
            with lock:
                resp = clef.systemone(req, max_length=MAX_LEN, collect_timing=COLLECT_TIMING)
            resp["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            if COLLECT_TIMING and "timing_ms" in resp:
                resp["timing_ms"]["decode_ms"] = round((t0 - t_req) * 1000, 2)
            self._send(200, resp)
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001 — keep serving; the bot treats errors as "no decision"
            log.exception("decision failed")
            self._send(500, {"error": repr(e)})

    def log_message(self, fmt, *args):
        pass


def _build_llm_kwargs() -> dict:
    kwargs = {
        "max_model_len": MAX_LEN,
        "gpu_memory_utilization": float(os.environ.get("CLEF_UTIL", 0.35)),
        "kv_cache_memory_bytes": int(os.environ.get("CLEF_KV_BYTES", 2 << 30)),
        "max_num_seqs": 1,
        # The driver sends his last frames with the current one (oldest first).
        "max_images": int(os.environ.get("CLEF_MAX_IMAGES", 3)),
        "mm_processor_cache_gb": float(os.environ.get("CLEF_MM_CACHE_GB", 0.5)),
    }
    if os.environ.get("CLEF_ENFORCE_EAGER", "0") == "1":
        kwargs["enforce_eager"] = True

    comp_cfg: dict = {}
    if os.environ.get("CLEF_COMPILE_MM", "0") == "1":
        comp_cfg["compile_mm_encoder"] = True
        comp_cfg["cudagraph_mm_encoder"] = True
    cg_sizes = os.environ.get("CLEF_CUDAGRAPH_SIZES", "").strip()
    if cg_sizes:
        comp_cfg["cudagraph_capture_sizes"] = [int(s) for s in cg_sizes.split(",") if s.strip()]
    if comp_cfg:
        kwargs["compilation_config"] = comp_cfg
    return kwargs


def main():
    global clef
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    t0 = time.time()
    clef = ClefVLLM(PATH, **_build_llm_kwargs())

    # Warm up both text-only and 384x224 image paths so Triton kernels JIT before /health is 200.
    warm_text = {"model": "clef", "state": "warmup", "questions": {"q": {"type": "noul", "instructions": "warm?"}}}
    for _ in range(2):
        clef.systemone(warm_text, max_length=MAX_LEN)
    if int(os.environ.get("CLEF_MAX_IMAGES", 3)) > 0:
        dummy_img = Image.new("RGB", (384, 224), (64, 128, 64))
        warm_img = {
            "model": "clef",
            "state": "warmup image",
            "images": [dummy_img],
            "_image_uuids": ["__warmup_img_384x224__"],
            "questions": {"q": {"type": "noul", "instructions": "warm?"}},
        }
        for _ in range(2):
            clef.systemone(warm_img, max_length=MAX_LEN)

    log.info("clef ready in %.1fs (model=%s)", time.time() - t0, MODEL_NAME)
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("CLEF_PORT", 11437))), Handler).serve_forever()


if __name__ == "__main__":
    main()
