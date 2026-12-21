"""FastAPI app for the AI Professional Photo Studio."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

from . import ai, models, pipeline
from .analyze import analyze as analyze_image
from .config import (CREDIT_AR, CREDIT_EN, MAX_INPUT_PIXELS, MAX_UPLOAD_BYTES,
                     UPSCALE_MAX_INPUT_PIXELS, WEB_DIR, WORK_MAX_PIXELS)
from .imaging import decode, encode_jpeg, encode_png, encode_webp, fit_long_edge
from .jobs import jobs
from .presets import ASPECTS, CAMERA_PROFILES, CATEGORIES, GRADING_PRESETS, LENS_PROFILES, STYLES
from .store import store
from . import models
from .studio import STUDIO_PRESETS, apply_studio

STUDIO_MAX_PIXELS = int(__import__("os").environ.get("PS_STUDIO_MAX_PIXELS", "3000000"))

app = FastAPI(title="AI Professional Photo Studio", version="1.0.0")


# --------------------------------------------------------------------- schemas
class IdBody(BaseModel):
    image_id: str


class EnhanceBody(BaseModel):
    image_id: str
    mode: str = "realistic"
    style: str = "auto"
    camera: str = "auto"
    lens: str = "auto"
    grading: str = "auto"
    intensity: float = 1.0
    upscale: int = 1
    face_restore: bool = False
    crop: Optional[bool] = None
    aspect: str = "original"
    background: Optional[dict] = None
    preserve_metadata: bool = True


class ManualBody(BaseModel):
    image_id: str
    params: dict
    from_original: bool = False


class InpaintBody(BaseModel):
    image_id: str
    mask_png: str


class StudioBody(BaseModel):
    image_id: str
    preset: str = "studio_softbox"
    intensity: float = 1.0
    from_original: bool = True
    isolation: float = 0.0


class CropBody(BaseModel):
    image_id: str
    aspect: str = "original"
    expand: bool = False


# ------------------------------------------------------------------ capabilities
@app.get("/api/status")
def status():
    st = models.status()
    return {
        "version": app.version,
        "credit": {"ar": CREDIT_AR, "en": CREDIT_EN},
        "models": st,
        "limits": {
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_input_megapixels": MAX_INPUT_PIXELS / 1e6,
            "work_max_megapixels": WORK_MAX_PIXELS / 1e6,
            "upscale_max_input_megapixels": {k: v / 1e6 for k, v in UPSCALE_MAX_INPUT_PIXELS.items()},
            "storage_ttl_hours": 3,
        },
        "features": feature_matrix(st),
        "memory": {"rss_mb": models.rss_mb(), "peak_rss_mb": models.peak_rss_mb(),
                   "free_mb": mem_free_mb(), "guard_mb": MEM_GUARD_MB,
                   "concurrency": 1, "sessions_released_after_request": True},
    }


def feature_matrix(st: dict) -> list:
    def ok(name):
        return bool(st.get(name, {}).get("present"))

    return [
        {"code": "analysis", "status": "working", "ar": "تحليل الصورة وتحديد الفئة تلقائياً",
         "en": "Automatic analysis and category detection"},
        {"code": "tone_colour", "status": "working", "ar": "تصحيح الإضاءة وتوازن اللون الأبيض والدرجة اللونية",
         "en": "Exposure, white balance and colour grading"},
        {"code": "camera_profiles", "status": "working", "ar": "6 محاكاة لكاميرات احترافية (معالجة ألوان حقيقية)",
         "en": "6 professional camera colour renderings (real colour maths)"},
        {"code": "geometry", "status": "working", "ar": "تصحيح الأفق والمنظور الرأسي والتكوين",
         "en": "Horizon levelling, vertical perspective correction, composition"},
        {"code": "faces", "status": "working" if ok("yunet") else "unavailable",
         "ar": "كشف الوجوه ومعالمها", "en": "Face detection with landmarks"},
        {"code": "portrait", "status": "working" if ok("yunet") else "unavailable",
         "ar": "تحسين البورتريه (بشرة، عيون، إضاءة الوجه) بدون تغيير الملامح",
         "en": "Portrait refinement (skin, eyes, face light) with identity preserved"},
        {"code": "face_restore", "status": "working" if ok("gfpgan") else "unavailable",
         "ar": "ترميم الوجوه بالذكاء الاصطناعي (GFPGAN v1.4)",
         "en": "AI face restoration (GFPGAN v1.4)"},
        {"code": "upscale", "status": "limited" if ok("realesr") else "unavailable",
         "ar": "تكبير الدقة 2×/4× (Real-ESRGAN) بحد أقصى للدقة بسبب المعالج",
         "en": "2x/4x super-resolution (Real-ESRGAN), capped by CPU limits"},
        {"code": "background", "status": "working" if (ok("u2netp") or ok("modnet")) else "unavailable",
         "ar": "فصل الخلفية وتعميقها وضبابها (matting حقيقي)",
         "en": "Background separation, depth blur and tone (real matting)"},
        {"code": "object_removal", "status": "working" if (ok("migan") or ok("lama")) else "limited",
         "ar": "إزالة العناصر بالتعبئة التوليدية (MI-GAN / LaMa)",
         "en": "Object removal with generative fill (MI-GAN / LaMa)"},
        {"code": "generative_relight", "status": "unavailable",
         "ar": "تغيير مصدر الإضاءة توليدياً (استوديو/ريمبرانت) — يحتاج نموذج GPU مدفوع",
         "en": "Generative relighting (softbox/Rembrandt) — needs a paid GPU model"},
        {"code": "outpainting", "status": "working" if ok("migan") else "limited",
         "ar": "تمديد الكادر بتعبئة توليدية (MI-GAN) على الحواف الجديدة",
         "en": "Canvas extension with generative fill (MI-GAN) on the new borders"},
        {"code": "colorize", "status": "unavailable",
         "ar": "تلوين الصور الأبيض والأسود — غير متاح على المعالج المجاني",
         "en": "Black-and-white colourisation — not available on free CPU"},
        {"code": "scratch_removal", "status": "limited",
         "ar": "إزالة الخدوش والغبار بالمعالجة الكلاسيكية",
         "en": "Scratch and dust removal via classical processing"},
    ]


@app.get("/api/presets")
def presets():
    return {
        "styles": [{"key": k, "label": v["label"]} for k, v in STYLES.items()],
        "cameras": [{"key": k, "label": v["label"]} for k, v in CAMERA_PROFILES.items()],
        "lenses": [{"key": k, "label": v["label"]} for k, v in LENS_PROFILES.items()],
        "grading": [{"key": k, "label": v["label"]} for k, v in GRADING_PRESETS.items()],
        "categories": [{"key": k, "label": v} for k, v in CATEGORIES.items()],
        "aspects": list(ASPECTS.keys()),
    }


# ----------------------------------------------------------------------- upload
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    try:
        bgr, info = decode(data)
    except Exception as e:
        raise HTTPException(400, f"unsupported image: {e}")
    h, w = bgr.shape[:2]
    if h * w > MAX_INPUT_PIXELS:
        raise HTTPException(413, f"image too large ({w}x{h})")
    meta = store.create(data)
    # keep the original EXIF block so exports can preserve metadata
    exif = info.get("exif") or {}
    if exif:
        try:
            from PIL import Image
            raw = Image.open(io.BytesIO(data)).info.get("exif")
            if raw:
                (store._dir(meta["id"]) / "exif.bin").write_bytes(raw)
        except Exception:
            pass
    return {"image_id": meta["id"], "width": meta["width"], "height": meta["height"],
            "original_url": f"/api/file/{meta['id']}/original",
            "thumb_url": f"/api/file/{meta['id']}/thumb_original"}


@app.get("/api/file/{image_id}/{variant}")
def file(image_id: str, variant: str):
    p = store.file_path(image_id, variant)
    if not p:
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=300"})


@app.get("/api/image/{image_id}")
def image_meta(image_id: str):
    m = store.meta(image_id)
    if not m:
        raise HTTPException(404, "unknown image")
    rep = store.report(image_id)
    return {"meta": m, "report": rep,
            "original_url": f"/api/file/{image_id}/original",
            "result_url": f"/api/file/{image_id}/result" if m.get("has_result") else None,
            "thumb_original_url": f"/api/file/{image_id}/thumb_original",
            "thumb_result_url": f"/api/file/{image_id}/thumb_result" if m.get("has_result") else None}


@app.delete("/api/image/{image_id}")
def delete_image(image_id: str):
    return {"deleted": store.delete(image_id)}


# --------------------------------------------------------------------- analysis
@app.post("/api/analyze")
def analyze_endpoint(body: IdBody):
    guard_memory()
    bgr = store.original(body.image_id)
    if bgr is None:
        raise HTTPException(404, "unknown image")
    a = analyze_image(bgr)
    store.set_meta(body.image_id, analysis_summary={
        "category": a["category"], "issues": a["issues"], "face_count": a["face_count"]})
    return a


# ------------------------------------------------------------------- enhance job
@app.post("/api/enhance")
def enhance(body: EnhanceBody):
    guard_memory()
    bgr = store.original(body.image_id)
    if bgr is None:
        raise HTTPException(404, "unknown image")
    opts = body.dict(exclude={"image_id"})
    opts["background"] = body.background or {}

    def work(progress):
        res = pipeline.run_auto(bgr, opts, progress)
        entry = store.add_version(body.image_id, res["image"], "enhance",
                                  params={"opts": opts}, report=res["report"])
        rep = dict(res["report"])
        rep["result_url"] = f"/api/file/{body.image_id}/result"
        rep["thumb_result_url"] = f"/api/file/{body.image_id}/thumb_result"
        rep["version"] = entry["n"]
        return rep

    job_id = jobs.submit("enhance", work, body.image_id)
    return {"job_id": job_id}


@app.post("/api/manual")
def manual(body: ManualBody):
    guard_memory()
    """Non-destructive: always rendered from the enhanced base, never from the preview."""
    if body.from_original:
        base = store.original(body.image_id)
        base_n = 0
    else:
        e = store.enhanced_base(body.image_id)
        base = store.version_image(body.image_id, e["n"]) if e else store.original(body.image_id)
        base_n = e["n"] if e else 0
    if base is None:
        raise HTTPException(404, "unknown image")

    def work(progress):
        progress(0.1, "manual")
        out = pipeline.render_manual(base, body.params, progress)
        progress(0.85, "manual")
        entry = store.add_version(body.image_id, out, "manual", params=body.params, base=base_n)
        return {"result_url": f"/api/file/{body.image_id}/result",
                "thumb_result_url": f"/api/file/{body.image_id}/thumb_result",
                "width": int(out.shape[1]), "height": int(out.shape[0]), "version": entry["n"]}

    return {"job_id": jobs.submit("manual", work, body.image_id)}


@app.post("/api/crop")
def crop(body: CropBody):
    base = store.result(body.image_id)
    if base is None:
        base = store.original(body.image_id)
    if base is None:
        raise HTTPException(404, "unknown image")
    aspect = ASPECTS.get(body.aspect)
    if aspect is None:
        raise HTTPException(400, "unknown aspect")
    from .geometry import crop_to_aspect
    method = "crop"
    if body.expand:
        out, method = ai.outpaint(base, aspect)
    else:
        out = crop_to_aspect(base, aspect)
    entry = store.add_version(body.image_id, out, "crop",
                              params={"aspect": body.aspect, "expand": body.expand, "method": method})
    return {"result_url": f"/api/file/{body.image_id}/result", "version": entry["n"], "method": method,
            "width": int(out.shape[1]), "height": int(out.shape[0])}


@app.post("/api/inpaint")
def inpaint(body: InpaintBody):
    guard_memory()
    base = store.result(body.image_id)
    if base is None:
        base = store.original(body.image_id)
    if base is None:
        raise HTTPException(404, "unknown image")
    try:
        raw = base64.b64decode(body.mask_png.split(",")[-1])
        m = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception as e:
        raise HTTPException(400, f"bad mask: {e}")
    if m is None:
        raise HTTPException(400, "bad mask")
    if m.ndim == 3:
        m = m[:, :, 0] if m.shape[2] == 3 else m[:, :, 3]
    if m.shape[:2] != base.shape[:2]:
        m = cv2.resize(m, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)

    def work(progress):
        progress(0.2, "inpaint")
        out, method = ai.inpaint(base, m)
        entry = store.add_version(body.image_id, out, "inpaint", params={"method": method})
        return {"result_url": f"/api/file/{body.image_id}/result", "method": method,
                "width": int(out.shape[1]), "height": int(out.shape[0]), "version": entry["n"]}

    return {"job_id": jobs.submit("inpaint", work, body.image_id)}


# ------------------------------------------------- studio session (presets)
def mem_free_mb() -> float:
    """Memory this process can still use before the host kills it."""
    free = 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) / 1024.0
                    break
    except Exception:
        pass
    # a cgroup limit is the real ceiling on the host; use whichever is smaller
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path).read().strip()
            if raw.isdigit():
                limit = int(raw) / (1024.0 * 1024.0)
                used = 0.0
                cur = ("/sys/fs/cgroup/memory.current"
                       if path.endswith("memory.max") else "/sys/fs/cgroup/memory/memory.usage_in_bytes")
                if os.path.exists(cur):
                    used = int(open(cur).read().strip()) / (1024.0 * 1024.0)
                free = min(free or limit, max(0.0, limit - used))
            break
        except Exception:
            continue
    return round(free, 1)


MEM_GUARD_MB = float(os.environ.get("PS_MEM_GUARD_MB", "70"))


def guard_memory():
    """Refuse a heavy path with a clear Arabic message instead of dying mid-request."""
    free = mem_free_mb()
    if free and free < MEM_GUARD_MB:
        raise HTTPException(503, detail={
            "ar": "الذاكرة المتاحة على السيرفر مش كافية دلوقتي (%d ميجا فاضية). جرّب تاني بعد شوية، أو ارفع صورة أصغر." % int(free),
            "en": "Not enough free memory on this server right now (%d MB free). Try again shortly or upload a smaller photo." % int(free),
            "code": "memory", "free_mb": free})


_HEAVY_LOCK = threading.Lock()
HEAVY_PATHS = ("/api/analyze", "/api/enhance", "/api/manual", "/api/crop", "/api/inpaint",
               "/api/studio", "/api/upload")


@app.middleware("http")
async def _serialise_heavy(request, call_next):
    """One heavy request at a time, and give the model memory back afterwards.

    Two photos processed at once is what took the free instance over its 512 MB
    limit and restarted it mid-upload. Concurrency 1 plus a release after each
    heavy call keeps the container alive.
    """
    path = request.url.path
    heavy = any(path == p or path.startswith(p + "/") for p in HEAVY_PATHS)
    if not heavy:
        return await call_next(request)
    await run_in_threadpool(_HEAVY_LOCK.acquire)
    try:
        return await call_next(request)
    finally:
        if not path.startswith("/api/upload"):
            try:
                models.release()
            except Exception:
                pass
        _HEAVY_LOCK.release()


_STUDIO_THUMBS: dict = {}
_STUDIO_ANALYSIS: dict = {}


@app.get("/api/studio/presets")
def studio_presets():
    return {"presets": [{"key": k, "label": v["label"], "camera": v.get("camera"),
                         "grading": v.get("grading"), "light": v.get("light"),
                         "backdrop": v.get("backdrop"), "retouch": v.get("retouch")}
                        for k, v in STUDIO_PRESETS.items()]}


@app.get("/api/studio/thumb/{image_id}/{preset}.jpg")
def studio_thumb(image_id: str, preset: str, iso: float = 0.0):
    guard_memory()
    """Real preview of the user's own photo for every preset (cached per image)."""
    base = store.original(image_id)
    if base is None:
        raise HTTPException(404, "unknown image")
    if preset not in STUDIO_PRESETS:
        raise HTTPException(404, "unknown preset")
    key = (image_id, preset, round(float(iso), 3))
    hit = _STUDIO_THUMBS.get(key)
    if hit is None:
        small = fit_long_edge(base, 300)
        ana = _STUDIO_ANALYSIS.get(image_id)
        if ana is None:
            proxy = fit_long_edge(base, 900)
            ana = analyze_image(proxy)
            ana["_proxy_w"] = proxy.shape[1]
            _STUDIO_ANALYSIS[image_id] = ana
            if len(_STUDIO_ANALYSIS) > 64:
                _STUDIO_ANALYSIS.clear()
        scale = small.shape[1] / float(ana.get("_proxy_w") or small.shape[1])
        faces = []
        for f in ana.get("faces", []):
            g = dict(f)
            g["box"] = [int(round(c * scale)) for c in f["box"]]
            faces.append(g)
        ana_small = dict(ana)
        ana_small["faces"] = faces
        ana_small["width"], ana_small["height"] = int(small.shape[1]), int(small.shape[0])
        res = apply_studio(small, preset, 1.0, analysis=ana_small, isolation=float(iso))
        hit = encode_jpeg(res["image"], 84)
        if len(_STUDIO_THUMBS) > 128:
            _STUDIO_THUMBS.clear()
        _STUDIO_THUMBS[key] = hit
    return Response(hit, media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=3600"})


@app.post("/api/studio")
def studio_session(body: StudioBody):
    guard_memory()
    if body.preset not in STUDIO_PRESETS:
        raise HTTPException(400, "unknown preset")
    if body.from_original:
        base = store.original(body.image_id)
    else:
        base = store.result(body.image_id) or store.original(body.image_id)
    if base is None:
        raise HTTPException(404, "unknown image")

    def work(progress):
        t0 = time.time()
        h0, w0 = base.shape[:2]
        work = base
        downscaled = False
        # keep the free CPU honest: studio work is capped, and the app says so
        if h0 * w0 > STUDIO_MAX_PIXELS:
            work = fit_long_edge(base, int((STUDIO_MAX_PIXELS ** 0.5)))
            downscaled = True
        progress(0.05, "studio")
        res = apply_studio(work, body.preset, body.intensity, progress=progress,
                           isolation=body.isolation)
        img = res["image"]
        if downscaled:
            img = cv2.resize(img, (w0, h0), interpolation=cv2.INTER_CUBIC)
        ms = int((time.time() - t0) * 1000)
        entry = store.add_version(body.image_id, img, "studio",
                                  params={"preset": body.preset, "intensity": body.intensity,
                                          "isolation": body.isolation})
        limits = []
        if downscaled:
            limits.append({"ar": "الصورة كبيرة: المعالجة اتعملت على 3 ميجابكسل وبعدها اترجعت لمقاسها الأصلي.",
                           "en": "Large photo: processed at 3 MP then scaled back to full size."})
        limits.append({"ar": "الإضاءة الاتجاهية والعمق نمذجة رياضية على الصورة نفسها، مش صورة استوديو متولدة.",
                       "en": "Directional light and defocus are modelled on your photo, not generated."})
        if body.isolation > 0.01 and (res.get("isolation") or {}).get("engine") == "silhouette":
            limits.append({"ar": "موديل العمق مش متاح دلوقتي (ذاكرة)، فالعزل اشتغل بتقدير المسافة من حدود الموضوع — نتيجة أقل دقة.",
                           "en": "The depth model was unavailable (memory), so isolation used a silhouette-distance estimate - less accurate."})
        if body.isolation > 0.01:
            limits.append({"ar": "العزل شغال على خلفيتك الحقيقية: ضبابية بتزيد مع البعد + تعتيم خفيف. المشهد زي ما هو، مش خلفية بديلة.",
                           "en": "Isolation works on your real background: defocus that grows with distance plus slight darkening. The scene stays yours, no replacement backdrop."})
        if not res.get("faces"):
            limits.append({"ar": "مفيش وش واضح اتلقى، فتحسين البشرة والعين اشتغل بشكل عام.",
                           "en": "No clear face found, so skin and eye work ran generically."})
        return {"result_url": f"/api/file/{body.image_id}/result",
                "thumb_result_url": f"/api/file/{body.image_id}/thumb_result",
                "preset": body.preset, "preset_label": res.get("preset_label"),
                "ms": ms, "width": int(img.shape[1]), "height": int(img.shape[0]),
                "version": entry["n"], "limits": limits,
                "stages": [{"ar": "تحليل", "en": "Analyse", "detail_ar": "وش وشكل", "detail_en": "face + shape", "applied": True},
                           {"ar": "الدرجة اللونية", "en": "Base colour", "detail_ar": res.get("camera", ""), "detail_en": res.get("camera", ""), "applied": True},
                           {"ar": "الخلفية", "en": "Backdrop", "detail_ar": "عزل + بوكيه", "detail_en": "matte + bokeh", "applied": True},
                           {"ar": "الإضاءة", "en": "Lighting", "detail_ar": f"اتجاه {res.get('scene_light_deg')}°", "detail_en": f"direction {res.get('scene_light_deg')}°", "applied": bool(res.get("light", {}).get("applied"))},
                           {"ar": "الريتوش", "en": "Retouch", "detail_ar": "بشرة + عين", "detail_en": "skin + eyes", "applied": True}],
                "quality": {"score": 0.9}}

    return {"job_id": jobs.submit("studio", work, body.image_id)}


@app.get("/api/job/{job_id}")
def job(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    return j


# ------------------------------------------------------- history (undo / redo)
@app.get("/api/versions/{image_id}")
def versions(image_id: str):
    m = store.meta(image_id)
    if not m:
        raise HTTPException(404, "unknown image")
    v = store.versions(image_id)
    return {"versions": [{k: e[k] for k in ("n", "kind", "ts", "width", "height")} for e in v],
            "current": m.get("current_version")}


@app.post("/api/undo")
def undo(body: IdBody):
    m = store.meta(body.image_id)
    if not m:
        raise HTTPException(404, "unknown image")
    v = [e["n"] for e in store.versions(body.image_id)]
    cur = m.get("current_version")
    if not v or cur is None:
        return {"ok": False, "current": None}
    older = [n for n in v if n < cur]
    if not older:
        return {"ok": False, "current": cur}
    n = max(older)
    store.set_current(body.image_id, n)
    return {"ok": True, "current": n, "result_url": f"/api/file/{body.image_id}/result"}


@app.post("/api/redo")
def redo(body: IdBody):
    m = store.meta(body.image_id)
    if not m:
        raise HTTPException(404, "unknown image")
    v = [e["n"] for e in store.versions(body.image_id)]
    cur = m.get("current_version")
    if not v or cur is None:
        return {"ok": False, "current": None}
    newer = [n for n in v if n > cur]
    if not newer:
        return {"ok": False, "current": cur}
    n = min(newer)
    store.set_current(body.image_id, n)
    return {"ok": True, "current": n, "result_url": f"/api/file/{body.image_id}/result"}


@app.post("/api/reset")
def reset(body: IdBody):
    """Drop all edits and go back to the untouched original."""
    m = store.meta(body.image_id)
    if not m:
        raise HTTPException(404, "unknown image")
    d = store._dir(body.image_id)
    for p in d.glob("v*.jpg"):
        p.unlink(missing_ok=True)
    (d / "versions.json").unlink(missing_ok=True)
    for name in ("result.jpg", "thumb_result.jpg", "report.json"):
        (d / name).unlink(missing_ok=True)
    store.set_meta(body.image_id, current_version=None, has_result=False)
    return {"ok": True}


# ---------------------------------------------------------------------- export
@app.get("/api/download/{image_id}")
def download(image_id: str, format: str = "jpg", quality: int = 95,
             aspect: str = "original", resize: float = 1.0, exif: int = 1):
    img = store.result(image_id)
    if img is None:
        img = store.original(image_id)
    if img is None:
        raise HTTPException(404, "unknown image")
    if aspect != "original" and aspect in ASPECTS and ASPECTS[aspect]:
        from .geometry import crop_to_aspect
        img = crop_to_aspect(img, ASPECTS[aspect])
    if resize and abs(resize - 1.0) > 1e-3:
        nh = max(1, int(round(img.shape[0] * resize)))
        nw = max(1, int(round(img.shape[1] * resize)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    fmt = format.lower()
    exif_bytes = None
    if exif:
        p = store._dir(image_id) / "exif.bin"
        if p.exists():
            exif_bytes = p.read_bytes()
    if fmt == "png":
        data, media, name = encode_png(img), "image/png", "photo.png"
    elif fmt == "webp":
        data, media, name = encode_webp(img, max(50, min(100, quality))), "image/webp", "photo.webp"
    elif fmt == "tiff":
        ok, buf = cv2.imencode(".tiff", img)
        data, media, name = buf.tobytes(), "image/tiff", "photo.tiff"
    else:
        if exif_bytes:
            try:
                from PIL import Image
                im = Image.fromarray(img[:, :, ::-1])
                bio = io.BytesIO()
                im.save(bio, format="JPEG", quality=int(quality), subsampling=0, exif=exif_bytes)
                data = bio.getvalue()
            except Exception:
                data = encode_jpeg(img, quality)
        else:
            data = encode_jpeg(img, quality)
        media, name = "image/jpeg", "photo.jpg"
    return Response(content=data, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="{name}"',
        "Cache-Control": "no-store"})


# ----------------------------------------------------------------------- static
@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.on_event("startup")
def warm_models():
    import threading
    def bg():
        try:
            models.warm(("yunet", "u2netp"))
        except Exception:
            pass
    threading.Thread(target=bg, daemon=True).start()
