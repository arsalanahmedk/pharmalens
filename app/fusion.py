from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUSION_PATH = ROOT / "models" / "fusion.json"

# Default logistic weights; scripts/evaluate.py recalibrates them on the
# validation products and writes models/fusion.json.
DEFAULT = {
    "intercept": -2.35,
    "weights": {"visual_risk": 1.5, "knn_risk": 2.0, "anomaly_score": 2.0,
                "ocr_mismatch": 1.5, "margin_risk": 0.8},
    "thresholds": {"refer": 0.30, "strong": 0.70},
    "calibrated_on": "defaults (run scripts/evaluate.py to calibrate)",
}


def load_fusion() -> dict:
    if FUSION_PATH.exists():
        try:
            data = json.loads(FUSION_PATH.read_text(encoding="utf-8"))
            if "weights" in data and "intercept" in data:
                merged = {**DEFAULT, **data}
                merged["weights"] = {**DEFAULT["weights"], **data["weights"]}
                merged["thresholds"] = {**DEFAULT["thresholds"], **data.get("thresholds", {})}
                return merged
        except Exception:
            pass
    return DEFAULT


def visual_risk(similarity: float) -> float:
    """Map top-1 cosine similarity to a 0..1 risk contribution."""
    return float(min(max((0.90 - similarity) / 0.55, 0.0), 1.0))


def knn_risk(nearest_reference_similarity: float) -> float:
    """Distance to the closest genuine reference photo of the top product."""
    return float(min(max(1.0 - nearest_reference_similarity, 0.0), 1.0))


def margin_risk(margin: float) -> float:
    return float(min(max((0.08 - margin) / 0.08, 0.0), 1.0))


def suspicion(features: dict, fusion: dict | None = None) -> float:
    f = fusion or load_fusion()
    z = float(f["intercept"])
    for key, weight in f["weights"].items():
        z += float(weight) * float(features.get(key, 0.5))
    return float(1.0 / (1.0 + math.exp(-z)))


def decide(score: float, abstain_reason: str | None, fusion: dict | None = None) -> dict:
    f = fusion or load_fusion()
    refer = float(f["thresholds"]["refer"])
    strong = float(f["thresholds"]["strong"])
    if abstain_reason:
        return {"decision": "abstain", "label": "Abstain — refer to pharmacist / retake photo",
                "reason": abstain_reason}
    if score < refer:
        return {"decision": "no_flag",
                "label": "No flag — pharmacist makes the final decision", "reason": None}
    if score <= strong:
        return {"decision": "refer", "label": "Refer to pharmacist for manual checking",
                "reason": None}
    return {"decision": "do_not_sell",
            "label": "Strong suspicion — do not sell; pharmacist verification required",
            "reason": None}
