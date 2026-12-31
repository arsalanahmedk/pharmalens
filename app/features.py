from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
EMBED_DIM = 256


def l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else x


def _hist(values: np.ndarray, bins: int, lo: float, hi: float) -> np.ndarray:
    h, _ = np.histogram(values, bins=bins, range=(lo, hi))
    h = h.astype(np.float32)
    return h / max(float(h.sum()), 1.0)


def handcrafted_raw(rgb: np.ndarray) -> np.ndarray:
    """Deterministic colour/layout/texture descriptor used as an offline fallback."""
    img = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)

    parts: list[np.ndarray] = []
    # 4x4 spatial Lab means: captures colour-band and logo position.
    spatial = []
    for i in range(4):
        for j in range(4):
            patch = lab[i * 48:(i + 1) * 48, j * 48:(j + 1) * 48]
            spatial.extend((patch.mean(axis=(0, 1)) / np.array([255, 255, 255])).tolist())
    parts.append(np.asarray(spatial, dtype=np.float32) * 1.4)

    # Hue/saturation histogram.
    h_hist = _hist(hsv[:, :, 0], 18, 0, 180)
    s_hist = _hist(hsv[:, :, 1], 8, 0, 256)
    parts.append(np.concatenate([h_hist, s_hist]) * 1.2)

    # Gradient-orientation histogram in 4x4 cells (layout of printed text).
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)  # 0..1
    hog = []
    for i in range(4):
        for j in range(4):
            m = mag[i * 48:(i + 1) * 48, j * 48:(j + 1) * 48].reshape(-1)
            a = ang[i * 48:(i + 1) * 48, j * 48:(j + 1) * 48].reshape(-1)
            bins = np.minimum((a * 8).astype(int), 7)
            cell = np.bincount(bins, weights=m, minlength=8).astype(np.float32)
            hog.extend((cell / max(float(cell.sum()), 1.0)).tolist())
    parts.append(np.asarray(hog, dtype=np.float32) * 1.6)

    # Low-frequency DCT of luminance.
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(small / 255.0)[:8, :8].reshape(-1).astype(np.float32)
    parts.append(np.tanh(dct) * 0.8)

    # Edge density by quadrant.
    edges = cv2.Canny(gray.astype(np.uint8), 60, 160).astype(np.float32) / 255.0
    edge_cells = []
    for i in range(4):
        for j in range(4):
            edge_cells.append(float(edges[i * 48:(i + 1) * 48, j * 48:(j + 1) * 48].mean()))
    parts.append(np.asarray(edge_cells, dtype=np.float32) * 2.0)
    return np.concatenate(parts).astype(np.float32)


def _random_projection(in_dim: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((in_dim, EMBED_DIM), dtype=np.float32) / np.sqrt(in_dim)).astype(np.float32)


class Embedder:
    """DINOv2 ViT-S/14 ONNX when available; deterministic fallback otherwise.

    The 384-d DINOv2 CLS vector is projected to the 256-d space required by
    the methodology.  If scripts/train_prototypical.py has produced
    models/projection.npz, that trained head is used; otherwise a fixed
    seeded projection is used so enrolment and query embeddings always match.
    """

    def __init__(self) -> None:
        self.mode = os.getenv("PHARMALENS_EMBEDDER", "auto").lower()
        self.session = None
        self.input_name = None
        self.input_size = 224
        self.projection: np.ndarray | None = None
        self.backend_id = "handcrafted-v1"
        if self.mode != "handcrafted":
            self._try_dino()

    def _try_dino(self) -> None:
        model = MODELS / "dinov2-small.onnx"
        if not model.exists():
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_mem_pattern = True
            self.session = ort.InferenceSession(
                str(model), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            shape = inp.shape
            # Fixed spatial size if the export declares one, else 224.
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
                self.input_size = int(shape[2])
            proj_path = MODELS / "projection.npz"
            if proj_path.exists():
                data = np.load(proj_path)
                w = np.asarray(data["W"], dtype=np.float32)
                if w.shape[1] == EMBED_DIM:
                    self.projection = w
                    digest = hashlib.sha256(proj_path.read_bytes()).hexdigest()[:8]
                    self.backend_id = f"dinov2-vits14-onnx+trained-head-{digest}"
                    return
            self.backend_id = "dinov2-vits14-onnx+seeded-projection"
        except Exception:
            self.session = None
            self.backend_id = "handcrafted-v1"

    def _project(self, raw: np.ndarray) -> np.ndarray:
        if self.projection is None or self.projection.shape[0] != raw.shape[0]:
            self.projection = _random_projection(raw.shape[0])
        return l2(raw @ self.projection)

    def raw_embedding(self, rgb384: np.ndarray) -> np.ndarray:
        if self.session is not None:
            size = self.input_size
            img = cv2.resize(rgb384, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = ((img - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
            out = self.session.run(None, {self.input_name: x})[0]
            out = np.asarray(out, dtype=np.float32)
            # (1, tokens, 384) -> CLS token; (1, 384) -> itself.
            return l2(out[0, 0] if out.ndim == 3 else out.reshape(-1))
        return handcrafted_raw(rgb384)

    @property
    def raw_backend_id(self) -> str:
        return "dinov2-vits14-onnx" if self.session is not None else "handcrafted-v1"

    def project_raw(self, raw: np.ndarray) -> np.ndarray:
        return self._project(np.asarray(raw, dtype=np.float32))

    def embed(self, rgb384: np.ndarray) -> np.ndarray:
        return self._project(self.raw_embedding(rgb384))

    def embed_many(self, images: list[np.ndarray]) -> np.ndarray:
        if not images:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        return np.stack([self.embed(im) for im in images]).astype(np.float32)


def print_features(rgb384: np.ndarray) -> np.ndarray:
    """Colour + layout descriptor for the print/anomaly branch."""
    img = cv2.resize(rgb384, (160, 160), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    # 2-D a/b chroma histogram (8x8) — sensitive to recolouring.
    hist = cv2.calcHist([lab], [1, 2], None, [8, 8], [0, 256, 0, 256]).reshape(-1).astype(np.float32)
    hist /= max(float(hist.sum()), 1.0)
    # Down-sampled edge map — sensitive to logo/text layout shifts.
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
    edge_small = cv2.resize(edges, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
    # Colour moments per channel.
    moments = []
    for c in range(3):
        ch = lab[:, :, c].astype(np.float32) / 255.0
        moments.extend([float(ch.mean()), float(ch.std())])
    return np.concatenate([hist * 2.0, edge_small * 1.5, np.asarray(moments, dtype=np.float32)]).astype(np.float32)


def print_distance(query: np.ndarray, references: list[np.ndarray]) -> float:
    """0 = identical print, 1 = very different. Uses the closest reference."""
    if not references:
        return 0.5
    best = 1.0
    for ref in references:
        # Histogram part: intersection distance.
        qh, rh = query[:64], ref[:64]
        inter = float(np.minimum(qh, rh).sum() / max(float(rh.sum()), 1e-9))
        hist_d = 1.0 - min(max(inter, 0.0), 1.0)
        # Edge/layout part: normalised L1.
        qe, re_ = query[64:320], ref[64:320]
        edge_d = float(np.abs(qe - re_).mean() / (np.abs(re_).mean() + 0.05))
        edge_d = min(edge_d, 1.0)
        # Colour moments.
        mom_d = float(np.linalg.norm(query[320:] - ref[320:]) / 0.6)
        mom_d = min(mom_d, 1.0)
        d = 0.45 * hist_d + 0.35 * edge_d + 0.20 * mom_d
        best = min(best, d)
    return float(min(max(best, 0.0), 1.0))
