#!/usr/bin/env python3
"""Enrol every manifest product (up to 5 reference photos) into the catalogue."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from common import load_manifest  # noqa: E402
from app.catalogue import Catalogue  # noqa: E402
from app.pipeline import load_rgb_path  # noqa: E402


def main() -> int:
    manifest = load_manifest()
    catalogue = Catalogue()
    # Start clean so the shipped catalogue matches the current embedder.
    catalogue.data = {"version": 1, "embedding_backend": catalogue.embedder.backend_id,
                      "products": []}
    catalogue.save()
    rng = np.random.default_rng(42)
    for product in manifest["products"]:
        images = list(product["images"])
        rng.shuffle(images)
        chosen = images[:5]
        meta = {"product_id": product["product_id"], "name": product["name"],
                "generic": product["name"], "strength": product.get("strength", ""),
                "manufacturer": "", "pack_type": product.get("pack_type", "strip/box"),
                "batch": "", "expiry": "",
                "source": "medicine-strip-dataset (Kaggle, MIT)"}
        record = catalogue.enrol(meta, [load_rgb_path(ROOT / im["path"]) for im in chosen])
        print(f"enrolled {record['name']} ({record['reference_count']} references)")
    print(f"catalogue ready: {len(catalogue.products())} products, "
          f"backend={catalogue.embedder.backend_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
