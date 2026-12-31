from __future__ import annotations

import re
from difflib import SequenceMatcher

import cv2
import numpy as np

_ENGINE = None
_ENGINE_TRIED = False


def warm_up() -> None:
    """Load OCR models + run one tiny pass so the first real request
    does not pay engine initialisation."""
    eng = _engine()
    if eng is not None:
        try:
            eng(np.full((64, 256, 3), 255, dtype=np.uint8), use_cls=False)
        except Exception:
            pass


def _engine():
    """RapidOCR (PaddleOCR-family ONNX models). Optional TrOCR is documented."""
    global _ENGINE, _ENGINE_TRIED
    if _ENGINE_TRIED:
        return _ENGINE
    _ENGINE_TRIED = True
    try:
        from rapidocr_onnxruntime import RapidOCR
        _ENGINE = RapidOCR()
    except Exception:
        _ENGINE = None
    return _ENGINE


def run_ocr(rgb: np.ndarray) -> dict:
    eng = _engine()
    if eng is None:
        return {"available": False, "engine": None, "lines": [], "text": ""}
    img = rgb
    h, w = img.shape[:2]
    if max(h, w) > 1024:
        scale = 1024 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    # CLAHE on luminance only for the OCR branch (never before print check).
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    try:
        # use_cls=False skips the angle-classifier model: aligned crops are
        # already upright, and it was ~40% of OCR time for identical text.
        result, _ = eng(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), use_cls=False)
    except Exception:
        return {"available": False, "engine": "rapidocr-onnx", "lines": [], "text": ""}
    lines = []
    for item in result or []:
        if len(item) >= 3:
            lines.append({"text": str(item[1]).strip(), "confidence": round(float(item[2]), 4)})
    lines = [ln for ln in lines if ln["text"]]
    return {"available": True, "engine": "rapidocr-onnx", "lines": lines,
            "text": " ".join(ln["text"] for ln in lines)}


_STRENGTH = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|ug|g|ml|iu|%)\b", re.I)
_EXPIRY = re.compile(
    r"(?:exp(?:iry)?|use by|best before)\D{0,8}(\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*\d{2,4})", re.I)
_BATCH = re.compile(r"(?:batch|lot|b\.?\s*no\.?|bn)[^A-Za-z0-9]{0,4}([A-Za-z0-9][A-Za-z0-9\-]{2,14})", re.I)
_DATE = re.compile(r"\b(\d{1,2}[/\-]\d{4}|\d{4}[/\-]\d{1,2})\b")


def extract_fields(text: str) -> dict:
    strength = _STRENGTH.search(text or "")
    expiry = _EXPIRY.search(text or "") or _DATE.search(text or "")
    batch = _BATCH.search(text or "")
    return {
        "strength": (strength.group(1) + strength.group(2).lower()) if strength else None,
        "expiry": expiry.group(1) if expiry else None,
        "batch": batch.group(1) if batch else None,
    }


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).strip()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fuzzy_ratio(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    lev = 1.0 - levenshtein(a, b) / max(len(a), len(b))
    return max(lev, SequenceMatcher(None, a, b).ratio())


def field_verification(ocr_text: str, fields: dict, product: dict) -> dict:
    """Compare OCR evidence with the catalogue entry of the top match."""
    text_n = _norm(ocr_text)
    checks: dict[str, float | None] = {}

    name = product.get("name", "")
    name_tokens = [t for t in _norm(name).split() if len(t) > 2 and not t.isdigit()]
    if name_tokens and text_n:
        hits = []
        for tok in name_tokens:
            if tok in text_n:
                hits.append(1.0)
            else:
                hits.append(max((fuzzy_ratio(tok, w) for w in text_n.split()), default=0.0))
        checks["name_match"] = float(np.mean(hits)) if hits else None
    else:
        checks["name_match"] = None

    expected_strength = _norm(str(product.get("strength") or ""))
    if not expected_strength:
        m = _STRENGTH.search(name)
        expected_strength = (m.group(1) + m.group(2).lower()) if m else ""
    if expected_strength and fields.get("strength"):
        checks["strength_match"] = 1.0 if _norm(fields["strength"]) == expected_strength else 0.0
    else:
        checks["strength_match"] = None

    if product.get("batch") and fields.get("batch"):
        checks["batch_match"] = fuzzy_ratio(str(fields["batch"]), str(product["batch"]))
    else:
        checks["batch_match"] = None

    if product.get("expiry") and fields.get("expiry"):
        checks["expiry_match"] = 1.0 if _norm(str(fields["expiry"])) == _norm(str(product["expiry"])) else 0.0
    else:
        checks["expiry_match"] = None

    available = [v for v in checks.values() if v is not None]
    if not ocr_text.strip():
        mismatch, evidence = 0.5, "no_ocr_text"
    elif available:
        mismatch, evidence = 1.0 - float(np.mean(available)), "fields_checked"
    else:
        mismatch, evidence = 0.5, "no_comparable_fields"
    return {"checks": {k: (round(v, 4) if v is not None else None) for k, v in checks.items()},
            "mismatch_score": round(float(min(max(mismatch, 0.0), 1.0)), 4),
            "evidence": evidence}
