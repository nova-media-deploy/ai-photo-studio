"""Real ONNX model integrations: super-resolution, face restoration, inpainting, matting."""
from __future__ import annotations

import math
from typing import Callable, List, Optional

import cv2
import numpy as np

from . import models
from .config import (FACE_RESTORE_MAX_FACES, FACE_RESTORE_MIN_PX, UPSCALE_OVERLAP,
                     UPSCALE_TILE)


def _sess(name):
    return models.get_session(name)


# ------------------------------------------------------------------ depth
def depth_map(bgr: np.ndarray, size: int = 392) -> Optional[np.ndarray]:
    """Monocular inverse depth at full resolution (0..1, 1 = nearest).

    Depth Anything V2 small, int8: 27 MB on disk, ~0.4 s and ~250 MB peak at 392 px,
    which fits the free host's 512 MB ceiling. Returns None when the model is absent,
    and the caller falls back to a matte-distance estimate it labels as such.
    """
    sess = _sess("depth")
    if sess is None:
        return None
    h, w = bgr.shape[:2]
    side = int(max(256, min(518, size)))
    small = cv2.resize(bgr, (side, side), interpolation=cv2.INTER_AREA)
    x = (small.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    try:
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    except Exception:
        return None
    d = np.asarray(out).reshape(out.shape[-2], out.shape[-1]).astype(np.float32)
    lo, hi = np.percentile(d, 1.0), np.percentile(d, 99.0)
    d = np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)
    return cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)


# ------------------------------------------------------------------ upscaling
def upscale(bgr: np.ndarray, scale: int = 2, progress: Optional[Callable[[float], None]] = None) -> np.ndarray:
    """Real-ESRGAN x4 model, tiled with feathered blending; downsampled for 2x."""
    sess = _sess("realesr")
    if sess is None:
        raise RuntimeError("super-resolution model unavailable")
    scale = 4 if scale not in (2, 4) else scale
    f = bgr.astype(np.float32) / 255.0
    rgb = f[:, :, ::-1]
    h, w = rgb.shape[:2]
    out_h, out_w = h * 4, w * 4
    acc = np.zeros((out_h, out_w, 3), np.float32)
    wacc = np.zeros((out_h, out_w, 1), np.float32)
    tile, overlap = UPSCALE_TILE, UPSCALE_OVERLAP
    step = tile - overlap
    ys = list(range(0, max(1, h - overlap), step))
    xs = list(range(0, max(1, w - overlap), step))
    total = max(1, len(ys) * len(xs))
    done = 0
    for y in ys:
        for x in xs:
            y1, x1 = min(y + tile, h), min(x + tile, w)
            ty, tx = max(0, y1 - tile), max(0, x1 - tile)
            patch = rgb[ty:y1, tx:x1]
            ph, pw = patch.shape[:2]
            pad_h, pad_w = tile - ph, tile - pw
            if pad_h or pad_w:
                patch = cv2.copyMakeBorder(patch, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            inp = patch.transpose(2, 0, 1)[None].astype(np.float32)
            out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
            out = np.clip(out.transpose(1, 2, 0), 0, 1)
            out = out[: ph * 4, : pw * 4]
            oy, ox = ty * 4, tx * 4
            oy2, ox2 = oy + out.shape[0], ox + out.shape[1]
            m = _feather_mask(out.shape[0], out.shape[1])[:, :, None]
            acc[oy:oy2, ox:ox2] += out * m
            wacc[oy:oy2, ox:ox2] += m
            done += 1
            if progress and done % 3 == 0:
                progress(done / total)
    merged = acc / np.maximum(wacc, 1e-6)
    res = np.clip(merged, 0, 1)
    if scale == 2:
        res = cv2.resize(res, (w * 2, h * 2), interpolation=cv2.INTER_AREA)
    if progress:
        progress(1.0)
    return (res[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)


def _feather_mask(h: int, w: int, border: int = 24) -> np.ndarray:
    m = np.ones((h, w), np.float32)
    b = min(border, max(1, h // 4), max(1, w // 4))
    ramp = np.linspace(0, 1, b, dtype=np.float32)
    m[:b, :] *= ramp[:, None]
    m[-b:, :] *= ramp[::-1][:, None]
    m[:, :b] *= ramp[None, :]
    m[:, -b:] *= ramp[::-1][None, :]
    return m


# ------------------------------------------------------------ face restoration
def face_restore(bgr: np.ndarray, faces: List[dict], strength: float = 0.8,
                 progress: Optional[Callable[[float], None]] = None) -> tuple:
    """GFPGAN v1.4 on aligned 512px face crops. Returns (image, faces_restored)."""
    sess = _sess("gfpgan")
    if sess is None or not faces:
        return bgr, 0
    h, w = bgr.shape[:2]
    out = bgr.copy()
    count = 0
    cand = [f for f in faces if min(f["box"][2], f["box"][3]) >= FACE_RESTORE_MIN_PX]
    cand = sorted(cand, key=lambda f: -f["area_ratio"])[:FACE_RESTORE_MAX_FACES]
    for i, fc in enumerate(cand):
        x, y, fw, fh = fc["box"]
        cx, cy = x + fw / 2.0, y + fh * 0.52
        side = max(fw, fh) * 1.75
        side = max(side, 64)
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
        px0, py0 = max(0, -x0), max(0, -y0)
        px1, py1 = max(0, x1 - w), max(0, y1 - h)
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(w, x1), min(h, y1)
        if x1c <= x0c or y1c <= y0c:
            continue
        crop = bgr[y0c:y1c, x0c:x1c]
        crop = cv2.copyMakeBorder(crop, py0, py1, px0, px1, cv2.BORDER_REFLECT_101)
        crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)
        ang = _eye_angle(fc)
        if abs(ang) > 1.5:
            M = cv2.getRotationMatrix2D((256, 256), ang, 1.0)
            crop = cv2.warpAffine(crop, M, (512, 512), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        inp = ((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
        try:
            res = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
        except Exception:
            continue
        res = np.clip(res.transpose(1, 2, 0), -1, 1)
        res = ((res + 1) / 2.0)[:, :, ::-1]
        if abs(ang) > 1.5:
            M = cv2.getRotationMatrix2D((256, 256), -ang, 1.0)
            res = cv2.warpAffine(res, M, (512, 512), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        res = (np.clip(res, 0, 1) * 255.0).astype(np.uint8)
        tgt_h, tgt_w = (y1c - y0c + py0 + py1), (x1c - x0c + px0 + px1)
        res = cv2.resize(res, (tgt_w, tgt_h), interpolation=cv2.INTER_CUBIC)
        res = res[py0:tgt_h - py1, px0:tgt_w - px1]
        if res.shape[:2] != (y1c - y0c, x1c - x0c):
            res = cv2.resize(res, (x1c - x0c, y1c - y0c), interpolation=cv2.INTER_CUBIC)
        orig = bgr[y0c:y1c, x0c:x1c]
        res = _match_colour(res, orig)
        m = np.zeros(orig.shape[:2], np.float32)
        ec = (int(orig.shape[1] / 2), int(orig.shape[0] / 2))
        axes = (int(orig.shape[1] * 0.36), int(orig.shape[0] * 0.36))
        cv2.ellipse(m, ec, axes, 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, min(orig.shape[:2]) * 0.05))
        local = _sharpness(bgr[y0c:y1c, x0c:x1c])
        if local > 420:
            continue        # already detailed: GFPGAN would only re-invent features
        eff = strength * (1.0 if local < 150 else 0.7 if local < 280 else 0.45)
        m = (m * eff)[:, :, None]
        blended = (res.astype(np.float32) * m + orig.astype(np.float32) * (1 - m))
        out[y0c:y1c, x0c:x1c] = np.clip(blended, 0, 255).astype(np.uint8)
        count += 1
        if progress:
            progress((i + 1) / max(1, len(cand)))
    return out, count


def _sharpness(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F, ksize=3).var())


def _eye_angle(fc: dict) -> float:
    try:
        (rx, ry), (lx, ly) = fc["landmarks"][0], fc["landmarks"][1]
        return math.degrees(math.atan2(ly - ry, lx - rx))
    except Exception:
        return 0.0


def _match_colour(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    s = src.astype(np.float32)
    r = ref.astype(np.float32)
    for c in range(3):
        sm, ss = s[:, :, c].mean(), s[:, :, c].std() + 1e-6
        rm, rs = r[:, :, c].mean(), r[:, :, c].std() + 1e-6
        s[:, :, c] = (s[:, :, c] - sm) * (rs / ss) * 0.85 + rm
    return np.clip(s, 0, 255).astype(np.uint8)


def face_detail(bgr: np.ndarray, faces: List[dict], progress: Optional[Callable[[float], None]] = None) -> tuple:
    """Face detail recovery with Real-ESRGAN on the face crops.

    Used when the larger GFPGAN model does not fit the host's memory. It restores
    genuine detail from the pixels (no invented identity), unlike a beauty filter.
    """
    sess = _sess("realesr")
    if sess is None or not faces:
        return bgr, 0
    h, w = bgr.shape[:2]
    out = bgr.copy()
    count = 0
    cand = sorted([f for f in faces if min(f["box"][2], f["box"][3]) >= 48],
                  key=lambda f: -f["area_ratio"])[:FACE_RESTORE_MAX_FACES]
    for i, fc in enumerate(cand):
        x, y, fw, fh = fc["box"]
        pad = 0.18
        x0 = int(max(0, x - fw * pad)); y0 = int(max(0, y - fh * pad))
        x1 = int(min(w, x + fw * (1 + pad))); y1 = int(min(h, y + fh * (1 + pad)))
        if x1 - x0 < 24 or y1 - y0 < 24:
            continue
        crop = bgr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        # keep the tile small: the model runs 4x, so cap the crop at 160px
        s = min(1.0, 160.0 / max(ch, cw))
        small = cv2.resize(crop, (max(16, int(cw * s)), max(16, int(ch * s))), interpolation=cv2.INTER_AREA)
        rgb = small[:, :, ::-1].astype(np.float32) / 255.0
        inp = rgb.transpose(2, 0, 1)[None]
        try:
            res = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
        except Exception:
            continue
        res = np.clip(res.transpose(1, 2, 0), 0, 1)[:, :, ::-1]
        res = cv2.resize((res * 255).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_AREA)
        res = _match_colour(res, crop)
        m = np.zeros((ch, cw), np.float32)
        cv2.ellipse(m, (cw // 2, ch // 2), (int(cw * 0.44), int(ch * 0.44)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, min(ch, cw) * 0.06))[:, :, None] * 0.75
        out[y0:y1, x0:x1] = np.clip(res.astype(np.float32) * m + crop.astype(np.float32) * (1 - m), 0, 255).astype(np.uint8)
        count += 1
        if progress:
            progress((i + 1) / max(1, len(cand)))
    return out, count


# ------------------------------------------------------------------- inpainting
def _migan_run(img_bgr: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    """MI-GAN generative fill. img/mask same size; mask 255 = hole. Returns BGR or None."""
    sess = _sess("migan")
    if sess is None:
        return None
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1024.0 / max(h, w))
    if scale < 1.0:
        nh, nw = int(round(h * scale)), int(round(w * scale))
        img = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    else:
        img, msk = img_bgr, mask
    nh, nw = img.shape[:2]
    nh8, nw8 = max(8, nh - nh % 8), max(8, nw - nw % 8)
    img = img[:nh8, :nw8]
    msk = msk[:nh8, :nw8]
    rgb = img[:, :, ::-1].astype(np.uint8).transpose(2, 0, 1)[None]
    # MI-GAN mask semantics: 255 = keep, 0 = hole to fill
    mk = np.where(msk > 127, 0, 255).astype(np.uint8)[None, None]
    try:
        out = sess.run(None, {"image": rgb, "mask": mk})[0][0]
    except Exception:
        return None
    out = out.transpose(1, 2, 0)[:, :, ::-1]
    if (nh8, nw8) != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


def inpaint(bgr: np.ndarray, mask: np.ndarray, progress: Optional[Callable[[float], None]] = None) -> tuple:
    """Generative object removal. MI-GAN first (small + fast), LaMa if allowed, Telea last."""
    h, w = bgr.shape[:2]
    m = (mask > 127).astype(np.uint8) * 255
    if m.sum() == 0:
        return bgr, "no-mask"
    m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=2)
    ys, xs = np.where(m > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    pad = int(max(32, 0.45 * max(y1 - y0, x1 - x0)))
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(h, y1 + pad), min(w, x1 + pad)
    region = bgr[y0:y1, x0:x1]
    rmask = m[y0:y1, x0:x1]
    if progress:
        progress(0.3)
    filled = _migan_run(region, rmask)
    method = "migan"
    if filled is None:
        sess = _sess("lama")
        if sess is not None:
            filled, method = _lama_region(region, rmask), "lama"
        else:
            out = cv2.inpaint(bgr, m, 5, cv2.INPAINT_TELEA)
            return out, "classical-telea"
    soft = cv2.GaussianBlur((rmask > 127).astype(np.float32), (0, 0), 2.5)[:, :, None]
    soft = np.clip(soft * 1.25, 0, 1)
    comp = filled.astype(np.float32) * soft + region.astype(np.float32) * (1 - soft)
    out = bgr.copy()
    out[y0:y1, x0:x1] = np.clip(comp, 0, 255).astype(np.uint8)
    if progress:
        progress(1.0)
    return out, method


def _lama_region(region: np.ndarray, rmask: np.ndarray) -> Optional[np.ndarray]:
    sess = _sess("lama")
    if sess is None:
        return None
    rh, rw = region.shape[:2]
    side = max(rh, rw)
    sq_img = np.zeros((side, side, 3), np.uint8)
    sq_msk = np.zeros((side, side), np.uint8)
    sq_img[:rh, :rw] = region
    sq_msk[:rh, :rw] = rmask
    if rh < side:
        sq_img[rh:, :] = sq_img[rh - 1:rh, :, :]
    if rw < side:
        sq_img[:, rw:] = sq_img[:, rw - 1:rw, :]
    img512 = cv2.resize(sq_img, (512, 512), interpolation=cv2.INTER_LINEAR)
    msk512 = cv2.resize(sq_msk, (512, 512), interpolation=cv2.INTER_NEAREST)
    inp = img512[:, :, ::-1].astype(np.float32) / 255.0
    inp = inp.transpose(2, 0, 1)[None]
    msk = (msk512 > 127).astype(np.float32)[None, None]
    try:
        res = sess.run(None, {sess.get_inputs()[0].name: inp, sess.get_inputs()[1].name: msk})[0][0]
    except Exception:
        return None
    res = np.clip(res.transpose(1, 2, 0), 0, 255)[:, :, ::-1].astype(np.uint8)
    return cv2.resize(res, (side, side), interpolation=cv2.INTER_CUBIC)[:rh, :rw]


def outpaint(bgr: np.ndarray, target_ratio: float, progress: Optional[Callable[[float], None]] = None) -> tuple:
    """Generative canvas extension: reflect to the new frame, then let MI-GAN fill the new bands."""
    from .geometry import expand_canvas
    extended, changed = expand_canvas(bgr, target_ratio)
    if not changed:
        return bgr, "no-change"
    h, w = bgr.shape[:2]
    eh, ew = extended.shape[:2]
    mask = np.zeros((eh, ew), np.uint8)
    if eh > h:
        pad = (eh - h) // 2
        mask[:pad + 2, :] = 255
        mask[pad + h - 2:, :] = 255
    if ew > w:
        pad = (ew - w) // 2
        mask[:, :pad + 2] = 255
        mask[:, pad + w - 2:] = 255
    filled = _migan_run(extended, mask)
    if filled is None:
        return extended, "edge-fill"
    soft = cv2.GaussianBlur((mask > 127).astype(np.float32), (0, 0), 6)[:, :, None]
    comp = filled.astype(np.float32) * soft + extended.astype(np.float32) * (1 - soft)
    if progress:
        progress(1.0)
    return np.clip(comp, 0, 255).astype(np.uint8), "migan-outpaint"


# ---------------------------------------------------------------------- matting
def matte(bgr: np.ndarray, prefer_portrait: bool = False) -> Optional[np.ndarray]:
    """Foreground alpha matte at full resolution (0..1 float, 1 = subject)."""
    h, w = bgr.shape[:2]
    name = "modnet" if prefer_portrait else "u2netp"
    sess = _sess(name)
    if sess is None:
        name = "u2netp" if name == "modnet" else "modnet"
        sess = _sess(name)
    if sess is None:
        return None
    size = 512 if name == "modnet" else 320
    small = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if name == "modnet":
        x = ((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
    else:
        mm, ss = rgb.mean(), rgb.std()
        x = ((rgb - mm) / max(ss, 1e-4)).transpose(2, 0, 1)[None].astype(np.float32)
    try:
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    except Exception:
        return None
    msk = out[0, 0]
    msk = (msk - msk.min()) / max(1e-6, msk.max() - msk.min())
    full = cv2.resize(msk.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    try:
        import cv2.ximgproc as xi  # type: ignore
        full = xi.guidedFilter(guide, full, 8, 1e-3)
    except Exception:
        pass
    return np.clip(full, 0, 1)
