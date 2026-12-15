#!/usr/bin/env python3
"""Fine-tune YOLO11n on the Medication Boxes dataset (optional, needs GPU/CPU time).

Converts the COCO polygons to YOLO format and trains with Ultralytics if it
is installed (`pip install ultralytics`).  The shipped demo uses the COCO
YOLO11n ONNX proposer plus OpenCV contour alignment, which is audited in
reports/EVALUATION.md; this script is the methodology's fine-tuning step
for when a labelled pharmacy dataset is collected.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "raw" / "medication_boxes"
OUT = ROOT / "data" / "processed" / "yolo_medicine_box"


def convert(split: str) -> int:
    ann = json.loads((BASE / "annotations" / f"instances_{split}.json").read_text())
    images = {im["id"]: im for im in ann["images"]}
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    count = 0
    for image in ann["images"]:
        src = BASE / split / image["file_name"]
        if not src.exists():
            found = list(BASE.rglob(image["file_name"]))
            if not found:
                continue
            src = found[0]
        shutil.copyfile(src, OUT / "images" / split / image["file_name"])
        lines = []
        for a in ann["annotations"]:
            if a["image_id"] != image["id"]:
                continue
            x, y, w, h = a["bbox"]
            lines.append(f"0 {(x + w / 2) / image['width']:.6f} {(y + h / 2) / image['height']:.6f} "
                         f"{w / image['width']:.6f} {h / image['height']:.6f}")
        (OUT / "labels" / split / (Path(image["file_name"]).stem + ".txt")).write_text(
            "\n".join(lines))
        count += 1
    return count


def main() -> int:
    if not BASE.exists():
        print("Run scripts/download_dataset.py --with-detector-data first", file=sys.stderr)
        return 2
    for split in ("train", "val", "test"):
        print(split, convert(split), "images converted")
    (OUT / "data.yaml").write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: medicine_box\n")
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics not installed. Dataset converted to", OUT)
        print("Install with: pip install ultralytics  then re-run this script to train.")
        return 0
    model = YOLO("yolo11n.pt")
    model.train(data=str(OUT / "data.yaml"), epochs=50, imgsz=640, batch=16,
                project=str(ROOT / "models" / "yolo_runs"), name="medicine_box")
    model.export(format="onnx", imgsz=640)
    print("Fine-tuned detector exported. Copy the ONNX file to models/yolo11n.onnx to use it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
