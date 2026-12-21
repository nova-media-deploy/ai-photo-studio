"""ONNX model registry: manifest, download, lazy sessions, availability."""
from __future__ import annotations

import json
import os
import threading
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import onnxruntime as ort

from .config import MAX_MODEL_MB, MODEL_ALLOWLIST, MODEL_DIR

HF = "https://huggingface.co"

MANIFEST: Dict[str, dict] = {
    "yunet": {
        "file": "face_detection_yunet_2023mar.onnx",
        "urls": ["https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
                 "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"],
        "bytes": 232589,
        "role": {"ar": "كشف الوجوه", "en": "Face detection"},
        "license": "MIT (OpenCV Zoo)",
    },
    "u2netp": {
        "file": "u2netp.onnx",
        "urls": ["https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"],
        "bytes": 4574861,
        "role": {"ar": "فصل الموضوع عن الخلفية", "en": "Subject / background separation"},
        "license": "Apache-2.0 (U^2-Net)",
    },
    "modnet": {
        "file": "modnet.onnx",
        "urls": [f"{HF}/ryusei-46/modnet-ONNX/resolve/main/onnx/model.onnx"],
        "bytes": 25888640,
        "role": {"ar": "تدقيق حدود الشعر (matting)", "en": "Portrait matting (hair edges)"},
        "license": "Apache-2.0 (MODNet)",
    },
    "realesr": {
        "file": "realesr-general-x4v3.onnx",
        "urls": [f"{HF}/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx"],
        "bytes": 4871181,
        "role": {"ar": "تكبير الدقة وإزالة الضوضاء", "en": "Super-resolution / denoise"},
        "license": "BSD-3-Clause (Real-ESRGAN)",
    },
    "gfpgan": {
        "file": "gfpgan14.onnx",
        "urls": [f"{HF}/Meeperomi/GFPGANv1.4-onnx/resolve/main/GFPGANv1.4.onnx"],
        "bytes": 340256686,
        "role": {"ar": "ترميم الوجوه", "en": "Face restoration"},
        "license": "Apache-2.0 (GFPGAN)",
    },
    "migan": {
        "file": "migan.onnx",
        "urls": [f"{HF}/andraniksargsyan/migan/resolve/main/migan.onnx"],
        "bytes": 29546882,
        "role": {"ar": "إزالة العناصر والتعبئة التوليدية (MI-GAN)", "en": "Object removal / generative fill (MI-GAN)"},
        "license": "MIT (MI-GAN)",
    },
    "depth": {
        "file": "depth_anything_v2_small_q8.onnx",
        "urls": [f"{HF}/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"],
        "bytes": 27258801,
        "role": {"ar": "خريطة العمق (تحكم في ضبابية الخلفية)", "en": "Monocular depth (defocus control)"},
        "license": "Apache-2.0 (Depth Anything V2)",
    },
    "lama": {
        "file": "lama_fp32.onnx",
        "urls": [f"{HF}/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"],
        "bytes": 208044816,
        "role": {"ar": "إزالة العناصر والتعبئة الذكية (LaMa)", "en": "Object removal / inpainting (LaMa)"},
        "license": "Apache-2.0 (LaMa)",
    },
}

_sessions: Dict[str, ort.InferenceSession] = {}
_lock = threading.Lock()
_status: Dict[str, str] = {}
_loading: set = set()


def model_path(name: str) -> Path:
    return MODEL_DIR / MANIFEST[name]["file"]


def allowed(name: str) -> bool:
    return not MODEL_ALLOWLIST or name in MODEL_ALLOWLIST


def available(name: str) -> bool:
    if not allowed(name):
        return False
    p = model_path(name)
    if not p.exists() or p.stat().st_size <= 1024:
        return False
    if MAX_MODEL_MB and p.stat().st_size / 1e6 > MAX_MODEL_MB:
        return False
    return True


def download(name: str, timeout: int = 900) -> bool:
    """Download a model if missing. Returns True when the file is present."""
    if not allowed(name):
        _status[name] = "disabled on this host (model allowlist)"
        return False
    if MAX_MODEL_MB and not available(name):
        _status[name] = f"disabled: model is larger than this host's {MAX_MODEL_MB} MB model budget"
        return False
    if available(name):
        return True
    spec = MANIFEST[name]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = model_path(name)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for url in spec["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "instinct-photo-studio/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size < 1024:
                raise RuntimeError("downloaded file too small")
            os.replace(tmp, dest)
            return True
        except Exception as e:  # try next mirror
            last_err = e
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    _status[name] = f"download failed: {last_err}"
    return False


def ensure_all(verbose: bool = False) -> Dict[str, bool]:
    out = {}
    for name in MANIFEST:
        ok = download(name)
        out[name] = ok
        if verbose:
            print(f"[models] {name}: {'ok' if ok else 'MISSING'}", flush=True)
    return out


def get_session(name: str, threads: Optional[int] = None) -> Optional[ort.InferenceSession]:
    """Lazily create (and cache) an inference session. Returns None if unavailable."""
    if name in _sessions:
        return _sessions[name]
    with _lock:
        if name in _sessions:
            return _sessions[name]
        if not available(name):
            if not download(name):
                return None
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or int(os.environ.get("PS_ORT_THREADS", 2))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        try:
            sess = ort.InferenceSession(str(model_path(name)), so, providers=["CPUExecutionProvider"])
        except Exception as e:
            _status[name] = f"load failed: {e}"
            return None
        _sessions[name] = sess
        _status[name] = "ready"
        return sess


def release(name: Optional[str] = None) -> None:
    """Drop cached sessions so their memory goes back to the OS.

    On a 512 MB free instance a resident ONNX session is the difference between
    serving the next photo and the container being killed, so every heavy request
    releases what it used when it finishes.
    """
    global _sessions
    with _lock:
        if name is None:
            _sessions = {}
            return
        _sessions.pop(name, None)


def peak_rss_mb() -> float:
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:
        return 0.0


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def status() -> dict:
    out = {}
    for name, spec in MANIFEST.items():
        out[name] = {
            "file": spec["file"],
            "present": available(name),
            "allowed": allowed(name),
            "loaded": name in _sessions,
            "role": spec["role"],
            "license": spec["license"],
            "note": _status.get(name, ""),
        }
    return out


def warm(names=("yunet", "u2netp")):
    for n in names:
        try:
            get_session(n)
        except Exception:
            pass
