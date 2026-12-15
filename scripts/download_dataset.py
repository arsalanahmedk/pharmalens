#!/usr/bin/env python3
"""Download and audit the public datasets used by PharmaLens.

Recognition / few-shot source (primary):
  "medicine strip dataset" by Amir Br on Kaggle (MIT licence) —
  smartphone photos of medicine packaging organised in one folder per
  medicine class, with multiple real photos per class.

Detector source (secondary, optional --with-detector-data):
  ApyHTML19/Medication_Boxes_Arabe_Latin on Hugging Face (MIT) — 676
  medication-box photos with COCO polygons for pack localisation audit.

Datasets considered and rejected are documented in docs/DATASET.md
(e.g. the Kaggle fake-vs-real set has an unknown licence; the Mendeley
Pharmassist file bytes require an OAuth token; dmedhi/indian-medicines
contains image URLs, not images, with ~1 image per product).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.catalogue import slugify  # noqa: E402

KAGGLE_SLUG = "amirbr/medicine-strip-dataset"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def phash(rgb: np.ndarray) -> str:
    gray = cv2.cvtColor(cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_RGB2GRAY).astype(np.float32)
    dct = cv2.dct(gray)[:8, :8]
    bits = (dct > np.median(dct)).reshape(-1)
    return "".join("1" if b else "0" for b in bits)


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def download_kaggle(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "medicine-strip-dataset.zip"
    if archive.exists() and archive.stat().st_size > 1_000_000:
        print(f"already downloaded: {archive} ({archive.stat().st_size/1e6:.1f} MB)")
        return archive
    url = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_SLUG}"
    print(f"downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "PharmaLens academic project"})
    with urllib.request.urlopen(req, timeout=300) as resp, archive.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    print(f"saved {archive} ({archive.stat().st_size/1e6:.1f} MB)")
    return archive


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-images", type=int, default=5,
                    help="minimum distinct images for a class to be usable")
    ap.add_argument("--per-product", type=int, default=14)
    ap.add_argument("--with-detector-data", action="store_true",
                    help="also download the Medication Boxes COCO dataset")
    args = ap.parse_args()

    raw = ROOT / "data" / "raw"
    archive = download_kaggle(raw)
    extract_dir = raw / "medicine_strip"
    if not extract_dir.exists():
        print("extracting ...")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract_dir)

    # Find class folders: directories that directly contain images.
    class_dirs: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(extract_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            class_dirs[path.parent.name].append(path)
    print(f"class folders found: {len(class_dirs)}")
    for name, files in sorted(class_dirs.items()):
        print(f"  {len(files):4d}  {name}")

    manifest_products = []
    audit_classes = {}
    for name, files in sorted(class_dirs.items()):
        kept, hashes = [], []
        for path in files:
            try:
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            except Exception:
                continue
            if min(rgb.shape[:2]) < 100:
                continue
            digest = phash(rgb)
            if any(hamming(digest, old) <= 4 for old in hashes):
                continue  # near-duplicate photo
            hashes.append(digest)
            kept.append({"path": str(path.relative_to(ROOT)), "phash": digest,
                         "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            if len(kept) >= args.per_product:
                break
        audit_classes[name] = {"files": len(files), "distinct_kept": len(kept)}
        if len(kept) >= args.min_images:
            strength = ""
            m = re.search(r"(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%))", name, re.I)
            if m:
                strength = m.group(1).replace(" ", "").lower()
            manifest_products.append({
                "product_id": slugify(name), "name": name, "strength": strength,
                "pack_type": "strip/box", "images": kept})

    if len(manifest_products) < 9:
        print(f"ERROR: only {len(manifest_products)} usable classes "
              f"(>={args.min_images} distinct images)", file=sys.stderr)
        return 2

    # Product-wise split 60/20/20, seeded — test products are unseen.
    rng = np.random.default_rng(42)
    order = list(range(len(manifest_products)))
    rng.shuffle(order)
    n = len(manifest_products)
    for rank, idx in enumerate(order):
        manifest_products[idx]["split"] = (
            "base" if rank < round(n * 0.6) else
            "validation" if rank < round(n * 0.8) else "test")

    manifest = {
        "source": "medicine strip dataset (Amir Br, Kaggle, MIT licence)",
        "source_url": "https://www.kaggle.com/datasets/amirbr/medicine-strip-dataset",
        "note": "Real smartphone photos of medicine packaging, one folder per "
                "medicine class. Near-duplicates removed by perceptual hash. "
                "Simulated counterfeits are generated separately and labelled.",
        "products": manifest_products,
    }
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    splits = Counter(p["split"] for p in manifest_products)
    audit = {
        "source": manifest["source"], "source_url": manifest["source_url"],
        "archive_mb": round(archive.stat().st_size / 1e6, 2),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "class_folders": len(class_dirs), "classes": audit_classes,
        "usable_products": len(manifest_products),
        "images_selected": sum(len(p["images"]) for p in manifest_products),
        "split_products": dict(splits),
        "split_images": {s: sum(len(p["images"]) for p in manifest_products if p["split"] == s)
                         for s in splits},
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "dataset_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: v for k, v in audit.items() if k != "classes"}, indent=2))

    if args.with_detector_data:
        from huggingface_hub import snapshot_download
        print("downloading Medication Boxes detector dataset ...")
        path = snapshot_download(
            "ApyHTML19/Medication_Boxes_Arabe_Latin", repo_type="dataset",
            local_dir=str(raw / "medication_boxes"))
        print("detector dataset at", path)
    print("manifest:", processed / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
