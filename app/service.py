from __future__ import annotations

import base64
import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from .catalogue import Catalogue
from .features import print_distance, print_features
from .fusion import decide, knn_risk, load_fusion, margin_risk, suspicion, visual_risk
from .ocr import extract_fields, field_verification, run_ocr
from .pipeline import detect_and_align, quality_check


_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pharmalens-ocr")


def _thumb_b64(rgb: np.ndarray, size: int = 320) -> str:
    im = Image.fromarray(rgb)
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class PharmaLensService:
    def __init__(self, catalogue: Catalogue | None = None) -> None:
        self.catalogue = catalogue or Catalogue()
        self.fusion = load_fusion()

    def identify(self, rgb: np.ndarray, run_ocr_branch: bool = True,
                 include_thumbnail: bool = True) -> dict:
        started = time.perf_counter()
        quality = quality_check(rgb)
        aligned, detection = detect_and_align(rgb)
        # OCR and embedding are independent ONNX branches; run them in
        # parallel (both release the GIL) instead of back to back.
        ocr_future = None
        if run_ocr_branch:
            ocr_future = _POOL.submit(run_ocr, aligned)
        embedding = self.catalogue.embedder.embed(aligned)
        matches = self.catalogue.match(embedding, top_k=5)
        print_feat = print_features(aligned)

        ocr = ocr_future.result() if ocr_future is not None else {
            "available": False, "engine": None, "lines": [], "text": ""}
        fields = extract_fields(ocr["text"])

        if not matches:
            return {
                "status": "empty_catalogue",
                "message": "No products are enrolled yet. Enrol 1–5 reference photos first.",
                "quality": quality, "detection": detection,
                "ocr": {**ocr, "fields": fields},
                "top5": [], "suspicion_score": None,
                "decision": {"decision": "abstain",
                             "label": "Abstain — empty catalogue", "reason": "empty_catalogue"},
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }

        top = matches[0]
        second_sim = matches[1]["similarity"] if len(matches) > 1 else 0.0
        margin = top["similarity"] - second_sim
        product = top["product"]
        ref_prints = [np.asarray(p, dtype=np.float32) for p in product.get("reference_prints", [])]
        anomaly = print_distance(print_feat, ref_prints)
        ref_embs = [np.asarray(e, dtype=np.float32)
                    for e in product.get("reference_embeddings", [])]
        nearest_ref = max((float(np.dot(embedding, e)) for e in ref_embs),
                          default=top["similarity"])
        verification = field_verification(ocr["text"], fields, product)

        features = {
            "visual_risk": round(visual_risk(top["similarity"]), 4),
            "knn_risk": round(knn_risk(nearest_ref), 4),
            "anomaly_score": round(float(anomaly), 4),
            "ocr_mismatch": verification["mismatch_score"],
            "margin_risk": round(margin_risk(margin), 4),
        }
        score = suspicion(features, self.fusion)

        abstain = None
        if not quality["ok"]:
            abstain = "quality_gate:" + ",".join(quality["issues"])
        elif top["similarity"] < 0.35:
            abstain = "weak_visual_evidence"
        elif margin < 0.005 and 0.30 <= score <= 0.70:
            abstain = "ambiguous_top_matches"

        result = {
            "status": "ok",
            "quality": quality,
            "detection": detection,
            "embedding": {"backend": self.catalogue.embedder.backend_id, "dimensions": 256},
            "top5": [{
                "rank": i + 1,
                "product_id": m["product"]["product_id"],
                "name": m["product"]["name"],
                "generic": m["product"].get("generic", ""),
                "strength": m["product"].get("strength", ""),
                "manufacturer": m["product"].get("manufacturer", ""),
                "pack_type": m["product"].get("pack_type", ""),
                "similarity": round(float(m["similarity"]), 4),
                "reference_count": m["product"].get("reference_count"),
            } for i, m in enumerate(matches)],
            "ocr": {**ocr, "fields": fields, "verification": verification},
            "scores": {**features,
                       "top1_similarity": round(float(top["similarity"]), 4),
                       "margin": round(float(margin), 4),
                       "nearest_reference_similarity": round(float(nearest_ref), 4)},
            "suspicion_score": round(float(score), 4),
            "decision": decide(score, abstain, self.fusion),
            "disclaimer": "PharmaLens never declares a pack genuine; the pharmacist makes the final decision.",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        if include_thumbnail:
            result["aligned_crop"] = _thumb_b64(aligned)
        return result
