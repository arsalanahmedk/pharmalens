from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.features import Embedder, print_features  # noqa: E402
from app.pipeline import detect_and_align, load_rgb_path, quality_check  # noqa: E402

MANIFEST = ROOT / "data" / "processed" / "manifest.json"
CACHE = ROOT / "data" / "processed" / "embedding_cache.npz"
CACHE_INDEX = ROOT / "data" / "processed" / "embedding_cache_index.json"


def load_manifest() -> dict:
    if not MANIFEST.exists():
        raise SystemExit("manifest missing — run scripts/download_dataset.py first")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def build_cache(embedder: Embedder | None = None, force: bool = False) -> dict:
    """Embed every manifest image once; cache raw embeddings + print features."""
    manifest = load_manifest()
    embedder = embedder or Embedder()
    entries = []
    for product in manifest["products"]:
        for image in product["images"]:
            entries.append({"product_id": product["product_id"], "name": product["name"],
                            "split": product["split"], "path": image["path"]})
    if CACHE.exists() and CACHE_INDEX.exists() and not force:
        index = json.loads(CACHE_INDEX.read_text(encoding="utf-8"))
        if index.get("backend") == embedder.raw_backend_id and len(index.get("entries", [])) == len(entries):
            data = np.load(CACHE)
            return {"entries": index["entries"], "raw": data["raw"],
                    "prints": data["prints"], "detections": index["detections"],
                    "qualities": index["qualities"], "embedder": embedder,
                    "manifest": manifest}
    raw, prints, detections, qualities = [], [], [], []
    for i, entry in enumerate(entries):
        rgb = load_rgb_path(ROOT / entry["path"])
        aligned, detection = detect_and_align(rgb)
        raw.append(embedder.raw_embedding(aligned))
        prints.append(print_features(aligned))
        detections.append(detection)
        qualities.append(quality_check(rgb))
        if (i + 1) % 25 == 0 or i + 1 == len(entries):
            print(f"embedded {i + 1}/{len(entries)}")
    raw_arr = np.stack(raw).astype(np.float32)
    print_arr = np.stack(prints).astype(np.float32)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, raw=raw_arr, prints=print_arr)
    CACHE_INDEX.write_text(json.dumps({
        "backend": embedder.raw_backend_id, "entries": entries,
        "detections": detections, "qualities": qualities}, indent=2), encoding="utf-8")
    return {"entries": entries, "raw": raw_arr, "prints": print_arr,
            "detections": detections, "qualities": qualities,
            "embedder": embedder, "manifest": manifest}


def projected(cache: dict) -> np.ndarray:
    embedder: Embedder = cache["embedder"]
    return np.stack([embedder.project_raw(r) for r in cache["raw"]]).astype(np.float32)


def by_product(cache: dict) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, entry in enumerate(cache["entries"]):
        groups.setdefault(entry["product_id"], []).append(i)
    return groups
