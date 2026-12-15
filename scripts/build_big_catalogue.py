#!/usr/bin/env python3
"""Clean all sources and build the large shipped catalogue.

Sources (all cleaned the same way before enrolment):
  1. Medicine strip dataset (Kaggle, MIT) - all 71 classes, up to 5 photos each
  2. Italian OTC medicines (Hugging Face, Apache-2.0) - 1 photo per product
  3. Tunisian Medicine Boxes (Hugging Face, MIT) - 1 photo per product

Cleaning, applied to every image:
  - must decode as an image, minimum dimension 100 px, sane aspect ratio
  - exact duplicates removed by MD5
  - near-duplicates removed by perceptual hash (Hamming distance <= 4)
  - extremely blurry images removed (Laplacian variance < 10)
  - EXIF/GPS stripped on load; product names normalised from filenames,
    strength extracted with a regex
Writes data/catalogue.json and reports/cleaning_report.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.catalogue import Catalogue, slugify  # noqa: E402
from app.pipeline import load_rgb_path  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
STRENGTH = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mg|mcg|g|ml|iu|%)\b", re.I)


def phash(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(cv2.resize(rgb, (32, 32)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    dct = cv2.dct(gray)[:8, :8]
    bits = (dct > np.median(dct)).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def clean_name(stem: str) -> tuple[str, str]:
    name = re.sub(r"[-_]+", " ", stem).strip()
    name = re.sub(r"\s+", " ", name)
    m = STRENGTH.search(name)
    strength = f"{m.group(1)}{m.group(2).lower()}" if m else ""
    return name.title(), strength


class Cleaner:
    def __init__(self) -> None:
        self.md5s: set[str] = set()
        self.hashes: list[int] = []
        self.rejected: Counter = Counter()
        self.kept = 0

    def accept(self, path: Path) -> np.ndarray | None:
        try:
            with Image.open(path) as im:
                im.verify()
            rgb = load_rgb_path(path)
        except Exception:
            self.rejected["corrupt"] += 1
            return None
        h, w = rgb.shape[:2]
        if min(h, w) < 100:
            self.rejected["too_small"] += 1
            return None
        if not (0.15 <= w / h <= 6.0):
            self.rejected["bad_aspect"] += 1
            return None
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in self.md5s:
            self.rejected["exact_duplicate"] += 1
            return None
        ph = phash(rgb)
        if any(bin(ph ^ old).count("1") <= 4 for old in self.hashes):
            self.rejected["near_duplicate"] += 1
            return None
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 10.0:
            self.rejected["too_blurry"] += 1
            return None
        self.md5s.add(digest)
        self.hashes.append(ph)
        self.kept += 1
        return rgb


def main() -> int:
    cleaner = Cleaner()
    catalogue = Catalogue()
    catalogue.data = {"version": 1,
                      "embedding_backend": catalogue.embedder.backend_id,
                      "products": []}
    real_save = catalogue.save
    catalogue.save = lambda: None  # batch: save once at the end
    per_source: Counter = Counter()
    seen_ids: set[str] = set()

    def enrol(meta: dict, images: list[np.ndarray]) -> None:
        pid = meta["product_id"]
        base, n = pid, 2
        while pid in seen_ids:
            pid = f"{base}-{n}"; n += 1
        seen_ids.add(pid)
        meta["product_id"] = pid
        catalogue.enrol(meta, images[:5])
        per_source[meta["source"]] += 1
        if sum(per_source.values()) % 100 == 0:
            print(f"  enrolled {sum(per_source.values())} products ...")

    # 1) Medicine strip: every class folder, up to 5 cleaned photos.
    strip_root = ROOT / "data" / "raw" / "medicine_strip"
    class_dirs = sorted({p.parent for p in strip_root.rglob("*")
                         if p.suffix.lower() in IMG_EXT})
    for class_dir in class_dirs:
        images = []
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMG_EXT or len(images) >= 5:
                continue
            rgb = cleaner.accept(path)
            if rgb is not None:
                images.append(rgb)
        if images:
            name, strength = clean_name(class_dir.name)
            enrol({"product_id": slugify(class_dir.name), "name": name,
                   "generic": name, "strength": strength, "manufacturer": "",
                   "pack_type": "strip/box",
                   "source": "medicine-strip-dataset (Kaggle, MIT)"}, images)

    # 2) Italian OTC: one cleaned photo per product.
    italian = ROOT / "data" / "raw" / "italian_otc" / "out"
    italian_names = {}
    meta_path = ROOT / "data" / "raw" / "italian_otc" / "medicines.json"
    if meta_path.exists():
        for row in json.loads(meta_path.read_text(encoding="utf-8")):
            if row.get("immagine") and row.get("nome"):
                italian_names[row["immagine"]] = row["nome"].replace("*", " ").title()
    if italian.exists():
        for path in sorted(italian.iterdir()):
            if path.suffix.lower() not in IMG_EXT:
                continue
            rgb = cleaner.accept(path)
            if rgb is None:
                continue
            name, strength = clean_name(path.stem)
            name = italian_names.get(path.name, name)
            enrol({"product_id": "it-" + slugify(path.stem), "name": name,
                   "generic": "", "strength": strength, "manufacturer": "",
                   "pack_type": "box",
                   "source": "italian-otc-medicines (Hugging Face, Apache-2.0)"}, [rgb])

    # 3) Tunisian boxes: one cleaned photo per product.
    tunisian = ROOT / "data" / "raw" / "tunisian_boxes" / "images"
    if tunisian.exists():
        for path in sorted(tunisian.iterdir()):
            if path.suffix.lower() not in IMG_EXT:
                continue
            rgb = cleaner.accept(path)
            if rgb is None:
                continue
            name, strength = clean_name(path.stem)
            enrol({"product_id": "tn-" + slugify(path.stem), "name": name,
                   "generic": "", "strength": strength, "manufacturer": "",
                   "pack_type": "box",
                   "source": "tunisian-medicine-boxes (Hugging Face, MIT)"}, [rgb])

    catalogue.save = real_save
    catalogue.save()
    report = {
        "products_enrolled": len(catalogue.products()),
        "products_by_source": dict(per_source),
        "images_kept_after_cleaning": cleaner.kept,
        "images_rejected": dict(cleaner.rejected),
        "cleaning_steps": [
            "decode validation", "minimum dimension 100px", "aspect ratio check",
            "exact duplicate removal (MD5)", "near-duplicate removal (perceptual hash)",
            "blur rejection (Laplacian variance < 10)", "EXIF/GPS stripped on load",
            "name normalisation + strength extraction",
        ],
        "embedding_backend": catalogue.embedder.backend_id,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
