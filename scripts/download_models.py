#!/usr/bin/env python3
"""Download the ONNX models used by PharmaLens (DINOv2 + YOLO11n)."""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

SOURCES = [
    # DINOv2 ViT-S/14 ONNX export (384-d CLS embedding), Apache-2.0 upstream.
    ("SpatialHub/dinov2-onnx", "dinov2_vits14.onnx", "dinov2-small.onnx"),
    # YOLO11n ONNX export with dynamic axes, AGPL-3.0 (Ultralytics).
    ("unileon-robotics/YOLO11-ONNX", "dynamic/yolo11n.onnx", "yolo11n.onnx"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Install dependencies first: pip install -r requirements.txt", file=sys.stderr)
        return 1
    MODELS.mkdir(parents=True, exist_ok=True)
    for repo, filename, target_name in SOURCES:
        target = MODELS / target_name
        if target.exists() and target.stat().st_size > 1_000_000:
            print(f"already present: {target} ({target.stat().st_size/1e6:.1f} MB)")
            continue
        print(f"downloading {repo}/{filename} ...")
        downloaded = hf_hub_download(repo_id=repo, filename=filename)
        shutil.copyfile(downloaded, target)
        print(f"saved {target} ({target.stat().st_size/1e6:.1f} MB) sha256={sha256(target)}")
    # Smoke-test both sessions.
    import onnxruntime as ort
    for name in ("dinov2-small.onnx", "yolo11n.onnx"):
        path = MODELS / name
        if path.exists():
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            print(f"{name}: input {inp.name} {inp.shape} -> "
                  f"{[(o.name, o.shape) for o in sess.get_outputs()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
