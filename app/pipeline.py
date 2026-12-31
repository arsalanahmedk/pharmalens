from __future__ import annotations

import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


MAX_EDGE = 1280


def load_rgb(data: bytes) -> np.ndarray:
    """Decode an uploaded photo, fix EXIF orientation, drop all metadata.

    Phone photos can be 4000px+; nothing downstream needs more than
    MAX_EDGE (alignment warps to 384, OCR reads the aligned crop), so
    downscale during decode.  JPEG draft mode decodes at reduced size
    directly, which is the single biggest saving on a small CPU.
    """
    with Image.open(io.BytesIO(data)) as im:
        try:
            im.draft("RGB", (1024, 1024))
        except Exception:
            pass
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > MAX_EDGE:
            im.thumbnail((MAX_EDGE, MAX_EDGE), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_rgb_path(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def quality_check(rgb: np.ndarray) -> dict:
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (min(w, 640), max(1, int(h * min(w, 640) / max(w, 1)))),
                       interpolation=cv2.INTER_AREA) if w > 640 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    glare = float(((hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 35)).mean())
    brightness = float(gray.mean())
    issues: list[str] = []
    if min(w, h) < 160:
        issues.append("image_too_small")
    if blur_var < 35:
        issues.append("blurry")
    if glare > 0.35:
        issues.append("severe_glare")
    if brightness < 35:
        issues.append("too_dark")
    if brightness > 245:
        issues.append("overexposed")
    return {
        "width": int(w), "height": int(h),
        "blur_variance": round(blur_var, 2),
        "glare_fraction": round(glare, 4),
        "brightness": round(brightness, 2),
        "ok": not issues,
        "issues": issues,
    }


def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[2] = pts[np.argmax(s)]   # bottom-right
    rect[1] = pts[np.argmin(d)]   # top-right
    rect[3] = pts[np.argmax(d)]   # bottom-left
    return rect


def _contour_quad(rgb: np.ndarray) -> tuple[np.ndarray | None, float]:
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else rgb.copy()
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(sh * sw)
    best, best_score = None, 0.0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        area = cv2.contourArea(cnt)
        ratio = area / img_area
        if ratio < 0.08 or ratio > 0.985:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            score = ratio
            if score > best_score:
                best, best_score = approx.reshape(4, 2).astype(np.float32), score
        elif best is None:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw * bh / img_area > 0.08:
                best = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float32)
                best_score = ratio * 0.7
    if best is None:
        return None, 0.0
    # Back to original coordinates.
    if scale < 1:
        best = best / scale
    return _order_quad(best), float(best_score)


class YoloDetector:
    """Optional YOLO11n ONNX pack proposer (COCO weights; see docs)."""

    CLASSES = {24: "backpack", 26: "handbag", 28: "suitcase", 39: "bottle",
               41: "cup", 67: "cell phone", 73: "book", 74: "clock"}

    def __init__(self) -> None:
        self.session = None
        path = MODELS / "yolo11n.onnx"
        if os.getenv("PHARMALENS_YOLO", "1") == "0" or not path.exists():
            return
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            shape = self.session.get_inputs()[0].shape
            self.size = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 640
        except Exception:
            self.session = None

    def detect(self, rgb: np.ndarray) -> dict | None:
        if self.session is None:
            return None
        h, w = rgb.shape[:2]
        size = self.size
        scale = min(size / w, size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = np.asarray(self.session.run(None, {self.input_name: x})[0], dtype=np.float32)
        pred = out[0].T if out.ndim == 3 else out.reshape(-1, 84)  # (anchors, 84)
        if pred.shape[1] < 85:
            scores = pred[:, 4:]
            cls = scores.argmax(axis=1)
            conf = scores.max(axis=1)
        else:
            return None
        best = None
        for i in np.where(conf > 0.25)[0]:
            c = int(cls[i])
            if c not in self.CLASSES:
                continue
            cx, cy, bw, bh = pred[i, :4]
            x1, y1 = (cx - bw / 2) / scale, (cy - bh / 2) / scale
            x2, y2 = (cx + bw / 2) / scale, (cy + bh / 2) / scale
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(w * h)
            if not (0.04 <= area_ratio <= 0.98):
                continue
            cand = {"bbox": [float(max(0, x1)), float(max(0, y1)),
                             float(min(w, x2)), float(min(h, y2))],
                    "class": self.CLASSES[c], "confidence": float(conf[i])}
            if best is None or cand["confidence"] > best["confidence"]:
                best = cand
        return best


_YOLO = None


def detect_and_align(rgb: np.ndarray, size: int = 384) -> tuple[np.ndarray, dict]:
    """Detect the pack and perspective-warp it to a size x size x 3 crop."""
    global _YOLO
    h, w = rgb.shape[:2]
    quad, contour_score = _contour_quad(rgb)
    method = "opencv-contour"
    yolo = None
    if quad is None:
        if _YOLO is None:
            _YOLO = YoloDetector()
        yolo = _YOLO.detect(rgb)
        if yolo:
            x1, y1, x2, y2 = yolo["bbox"]
            quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            method = f"yolo11n:{yolo['class']}"
    if quad is None:
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        quad = np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]],
                        dtype=np.float32)
        method = "centre-crop-fallback"
        contour_score = 0.0
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    aligned = cv2.warpPerspective(rgb, matrix, (size, size), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
    info = {
        "method": method,
        "confidence": round(float(contour_score if yolo is None else yolo["confidence"]), 4),
        "polygon_normalised": [[round(float(x / w), 4), round(float(y / h), 4)] for x, y in quad],
        "crop_size": [size, size, 3],
    }
    return aligned, info


def augment(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-only augmentation from the methodology (no horizontal flip)."""
    h, w = rgb.shape[:2]
    angle = float(rng.uniform(-15, 15))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, float(rng.uniform(0.9, 1.05)))
    out = cv2.warpAffine(rgb, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    alpha = float(rng.uniform(0.75, 1.25))   # contrast
    beta = float(rng.uniform(-25, 25))       # brightness
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (5, 5), 0)
    if rng.random() < 0.35:  # JPEG artefacts
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 85))])
        if ok:
            out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if rng.random() < 0.25:  # simulated glare patch
        overlay = out.copy()
        cx, cy = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        cv2.ellipse(overlay, (cx, cy), (int(w * 0.22), int(h * 0.12)),
                    float(rng.uniform(0, 180)), 0, 360, (255, 255, 255), -1)
        out = cv2.addWeighted(out, 0.72, overlay, 0.28, 0)
    return out


def simulate_counterfeit(rgb: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Labelled simulated alterations (reported separately, never as real fakes)."""
    out = rgb.copy()
    h, w = out.shape[:2]
    if kind == "recolour":
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + int(rng.integers(18, 45))) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.25, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif kind == "logo_shift":
        x, y = int(w * 0.08), int(h * 0.08)
        pw, ph = int(w * 0.34), int(h * 0.22)
        patch = out[y:y + ph, x:x + pw].copy()
        out[y:y + ph, x:x + pw] = (245, 245, 245)
        nx, ny = min(w - pw, x + int(w * 0.16)), min(h - ph, y + int(h * 0.10))
        out[ny:ny + ph, nx:nx + pw] = patch
    elif kind == "print_degrade":
        out = cv2.GaussianBlur(out, (7, 7), 0)
        out = np.clip(out.astype(np.float32) * 0.82 + 28, 0, 255).astype(np.uint8)
    elif kind == "expiry_alter":
        x, y = int(w * 0.55), int(h * 0.78)
        cv2.rectangle(out, (x, y), (min(w - 4, x + int(w * 0.4)), min(h - 4, y + int(h * 0.13))),
                      (250, 250, 250), -1)
        cv2.putText(out, "EXP 12/2099", (x + 6, y + int(h * 0.09)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 700), (20, 20, 20), 2, cv2.LINE_AA)
    elif kind == "spelling_patch":
        x, y = int(w * 0.10), int(h * 0.34)
        cv2.rectangle(out, (x, y), (min(w - 4, x + int(w * 0.55)), min(h - 4, y + int(h * 0.14))),
                      (250, 250, 250), -1)
        cv2.putText(out, "PARACETMOL", (x + 6, y + int(h * 0.10)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 600), (20, 20, 20), 2, cv2.LINE_AA)
    else:
        raise ValueError(f"unknown simulated alteration: {kind}")
    return out
