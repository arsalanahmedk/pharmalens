from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import numpy as np

from .features import Embedder, l2, print_features
from .pipeline import detect_and_align

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data" / "catalogue.json"


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "product"


class Catalogue:
    """JSON-backed prototype catalogue. Reference images are never stored."""

    def __init__(self, path: Path | None = None, embedder: Embedder | None = None) -> None:
        self.path = Path(os.getenv("PHARMALENS_CATALOGUE", str(path or DEFAULT_PATH)))
        self.embedder = embedder or Embedder()
        self.lock = threading.Lock()
        self.data: dict = {"version": 1, "embedding_backend": self.embedder.backend_id, "products": []}
        self._proto_matrix: np.ndarray | None = None
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("products"), list):
                    self.data = loaded
            except Exception:
                pass

    def save(self) -> None:
        self._proto_matrix = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def backend_matches(self) -> bool:
        return self.data.get("embedding_backend") == self.embedder.backend_id

    def products(self) -> list[dict]:
        return self.data.get("products", [])

    def summary(self) -> list[dict]:
        keys = ("product_id", "name", "generic", "strength", "manufacturer",
                "pack_type", "batch", "expiry", "source", "reference_count")
        return [{k: p.get(k) for k in keys} for p in self.products()]

    def enrol(self, meta: dict, images_rgb: list[np.ndarray], replace: bool = True) -> dict:
        if not (1 <= len(images_rgb) <= 5):
            raise ValueError("enrolment needs 1 to 5 reference photos")
        embeddings, prints = [], []
        for rgb in images_rgb:
            aligned, _ = detect_and_align(rgb)
            embeddings.append(self.embedder.embed(aligned))
            prints.append(print_features(aligned))
        proto = l2(np.mean(np.stack(embeddings), axis=0))
        product_id = meta.get("product_id") or slugify(meta["name"])
        record = {
            "product_id": product_id,
            "name": meta["name"],
            "generic": meta.get("generic", ""),
            "strength": meta.get("strength", ""),
            "manufacturer": meta.get("manufacturer", ""),
            "pack_type": meta.get("pack_type", "box"),
            "batch": meta.get("batch", ""),
            "expiry": meta.get("expiry", ""),
            "source": meta.get("source", "user-enrolled"),
            "reference_count": len(images_rgb),
            "prototype": [round(float(x), 6) for x in proto],
            "reference_embeddings": [[round(float(x), 6) for x in e] for e in embeddings],
            "reference_prints": [[round(float(x), 6) for x in p] for p in prints],
        }
        with self.lock:
            if not self.products() or not self.backend_matches:
                # A catalogue built by another embedder cannot be mixed.
                if self.products() and not self.backend_matches and not replace:
                    raise ValueError("catalogue embedding backend mismatch; rebuild the catalogue")
                if self.products() and not self.backend_matches:
                    self.data["products"] = []
                self.data["embedding_backend"] = self.embedder.backend_id
            existing = [p for p in self.products() if p["product_id"] == product_id]
            if existing and not replace:
                raise ValueError(f"product already enrolled: {product_id}")
            self.data["products"] = [p for p in self.products() if p["product_id"] != product_id]
            self.data["products"].append(record)
            self.save()
        return {k: record.get(k) for k in ("product_id", "name", "reference_count", "source")}

    def remove(self, product_id: str) -> bool:
        with self.lock:
            before = len(self.products())
            self.data["products"] = [p for p in self.products() if p["product_id"] != product_id]
            if len(self.data["products"]) != before:
                self.save()
                return True
            return False

    def _matrix(self) -> np.ndarray:
        """Cached L2-normalised prototype matrix (products x 256).

        Rebuilt only when the catalogue changes; matching is then one
        matrix-vector product instead of 1,063 Python-level conversions.
        """
        products = self.products()
        if self._proto_matrix is None or len(self._proto_matrix) != len(products):
            if products:
                mat = np.asarray([p["prototype"] for p in products], dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                self._proto_matrix = mat / np.maximum(norms, 1e-12)
            else:
                self._proto_matrix = np.empty((0, 256), dtype=np.float32)
        return self._proto_matrix

    def match(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        products = self.products()
        if not products:
            return []
        sims = self._matrix() @ l2(query_embedding)
        k = min(top_k, len(products))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [{"product": products[i], "similarity": float(sims[i])} for i in idx]
