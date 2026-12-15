#!/usr/bin/env python3
"""Evaluate PharmaLens on the downloaded dataset.

- Few-shot recognition: 1/3/5-shot, product-wise splits, Top-1/Top-5,
  macro-F1, bootstrap 95% CI, 10-way episodes on test products.
- Counterfeit screening: genuine held-out photos vs labelled simulated
  alterations; logistic fusion calibrated on validation products only,
  reported on test products (AUROC, AUPRC, recall at 5% false-alarm rate,
  abstain rate), plus ablations and a metadata-only shortcut baseline.
- Detector audit on Medication Boxes COCO annotations (IoU).
- OCR coverage on genuine test photos.
Writes reports/metrics.json, reports/EVALUATION.md and models/fusion.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, roc_auc_score,
                             roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from common import build_cache, by_product, projected  # noqa: E402
from app.features import l2, print_distance, print_features  # noqa: E402
from app.fusion import knn_risk, margin_risk, visual_risk  # noqa: E402
from app.ocr import extract_fields, field_verification, run_ocr  # noqa: E402
from app.pipeline import detect_and_align, load_rgb_path, simulate_counterfeit  # noqa: E402

FEATURES = ["visual_risk", "knn_risk", "anomaly_score", "ocr_mismatch", "margin_risk"]
ALTERATIONS = ["recolour", "logo_shift", "print_degrade", "expiry_alter", "spelling_patch"]


def bootstrap_ci(correct: np.ndarray, seed: int = 7) -> list[float]:
    if len(correct) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(1000)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def recognition(z: np.ndarray, entries, groups, split: str, shots: int,
                repeats: int = 40, seed: int = 99) -> dict:
    rng = np.random.default_rng(seed + shots)
    products = [pid for pid, idxs in groups.items()
                if entries[idxs[0]]["split"] == split and len(idxs) > shots]
    if not products:
        return {"products": 0}
    top1, top5, y_true, y_pred = [], [], [], []
    confused = Counter()
    names = {pid: entries[groups[pid][0]]["name"] for pid in products}
    for _ in range(repeats):
        protos, queries, labels = [], [], []
        for label, pid in enumerate(products):
            idxs = list(groups[pid]); rng.shuffle(idxs)
            protos.append(l2(z[idxs[:shots]].mean(axis=0)))
            for qi in idxs[shots:shots + 2]:
                queries.append(z[qi]); labels.append(label)
        sims = np.stack(queries) @ np.stack(protos).T
        order = np.argsort(-sims, axis=1)
        labels = np.asarray(labels)
        top1.extend((order[:, 0] == labels).tolist())
        top5.extend([labels[i] in order[i, :5] for i in range(len(labels))])
        y_true.extend(labels.tolist()); y_pred.extend(order[:, 0].tolist())
        for i in range(len(labels)):
            if order[i, 0] != labels[i]:
                confused[(names[products[labels[i]]], names[products[order[i, 0]]])] += 1
    top1 = np.asarray(top1, dtype=float)
    return {
        "products": len(products), "queries": int(len(top1)),
        "top1": round(float(top1.mean()), 4), "top1_ci95": bootstrap_ci(top1),
        "top5": round(float(np.mean(top5)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "most_confused": [{"true": a, "predicted": b, "count": c}
                          for (a, b), c in confused.most_common(5)],
    }


def episodic_10way(z, entries, groups, shots: int, episodes: int = 300) -> dict:
    rng = np.random.default_rng(2024 + shots)
    products = [pid for pid, idxs in groups.items()
                if entries[idxs[0]]["split"] == "test" and len(idxs) > shots]
    way = min(10, len(products))
    correct = total = 0
    for _ in range(episodes):
        chosen = list(rng.choice(products, size=way, replace=False))
        protos, queries, labels = [], [], []
        for label, pid in enumerate(chosen):
            idxs = list(groups[pid]); rng.shuffle(idxs)
            protos.append(l2(z[idxs[:shots]].mean(axis=0)))
            queries.append(z[idxs[shots]]); labels.append(label)
        sims = np.stack(queries) @ np.stack(protos).T
        correct += int((sims.argmax(axis=1) == np.asarray(labels)).sum())
        total += len(labels)
    return {"way": way, "episodes": episodes, "queries": total,
            "top1": round(correct / max(total, 1), 4)}


def screening_rows(cache, z, split: str, shots: int = 3, use_ocr: bool = True) -> list[dict]:
    """Genuine held-out queries + simulated alterations of the same photos."""
    entries, groups, embedder = cache["entries"], by_product(cache), cache["embedder"]
    products = [pid for pid, idxs in groups.items()
                if entries[idxs[0]]["split"] == split and len(idxs) > shots]
    rng = np.random.default_rng(555)
    support, protos = {}, {}
    for pid in products:
        idxs = list(groups[pid]); rng.shuffle(idxs)
        support[pid] = idxs[:shots]
        protos[pid] = l2(z[support[pid]].mean(axis=0))
    proto_matrix = np.stack([protos[pid] for pid in products])
    product_meta = {p["product_id"]: p for p in cache["manifest"]["products"]}

    rows = []
    for pid in products:
        query_idxs = [i for i in groups[pid] if i not in support[pid]][:2]
        for qi in query_idxs:
            rgb = load_rgb_path(ROOT / entries[qi]["path"])
            variants = [("genuine", rgb, z[qi], cache["prints"][qi])]
            for kind in ALTERATIONS:
                altered = simulate_counterfeit(rgb, kind, np.random.default_rng(hash((pid, qi, kind)) % 2**32))
                aligned, _ = detect_and_align(altered)
                variants.append((kind, altered, embedder.embed(aligned), print_features(aligned)))
            for kind, image, emb, pfeat in variants:
                sims = proto_matrix @ l2(emb)
                order = np.argsort(-sims)
                top_pid = products[order[0]]
                margin = float(sims[order[0]] - sims[order[1]]) if len(order) > 1 else float(sims[order[0]])
                anomaly = print_distance(pfeat, [cache["prints"][i] for i in support[top_pid]])
                nearest_ref = float(max(z[i] @ l2(emb) for i in support[top_pid]))
                if use_ocr:
                    aligned, _ = detect_and_align(image)
                    ocr = run_ocr(aligned)
                    fields = extract_fields(ocr["text"])
                    verification = field_verification(ocr["text"], fields, product_meta[top_pid])
                    ocr_mismatch = verification["mismatch_score"]
                    ocr_text = ocr["text"]
                else:
                    ocr_mismatch, ocr_text = 0.5, ""
                rows.append({
                    "split": split, "true_product": pid, "top_product": top_pid,
                    "kind": kind, "label": 0 if kind == "genuine" else 1,
                    "visual_risk": visual_risk(float(sims[order[0]])),
                    "knn_risk": knn_risk(nearest_ref),
                    "anomaly_score": float(anomaly),
                    "ocr_mismatch": float(ocr_mismatch),
                    "margin_risk": margin_risk(margin),
                    "top1_similarity": float(sims[order[0]]),
                    "ocr_text": ocr_text[:160],
                    "width": int(image.shape[1]), "height": int(image.shape[0]),
                })
            print(f"  screening {split} {entries[qi]['name']} done")
    return rows


def fit_fusion(rows: list[dict], feature_names: list[str]) -> LogisticRegression:
    x = np.asarray([[r[f] for f in feature_names] for r in rows], dtype=float)
    y = np.asarray([r["label"] for r in rows])
    model = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    model.fit(x, y)
    return model


def screening_metrics(rows: list[dict], scores: np.ndarray) -> dict:
    y = np.asarray([r["label"] for r in rows])
    fpr, tpr, _ = roc_curve(y, scores)
    allowed = fpr <= 0.05
    recall_at_5 = float(tpr[allowed].max()) if allowed.any() else 0.0
    by_kind = {}
    for kind in ["genuine"] + ALTERATIONS:
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
        if idx:
            by_kind[kind] = {"n": len(idx), "mean_suspicion": round(float(scores[idx].mean()), 4),
                             "flagged_rate_at_0.30": round(float((scores[idx] >= 0.30).mean()), 4)}
    abstain = float(np.mean([r["top1_similarity"] < 0.35 for r in rows]))
    return {
        "n_genuine": int((y == 0).sum()), "n_simulated": int((y == 1).sum()),
        "auroc": round(float(roc_auc_score(y, scores)), 4),
        "auprc": round(float(average_precision_score(y, scores)), 4),
        "recall_at_5pct_false_alarm": round(recall_at_5, 4),
        "abstain_rate_weak_visual": round(abstain, 4),
        "by_kind": by_kind,
    }


def detector_audit(limit: int = 140) -> dict:
    base = ROOT / "data" / "raw" / "medication_boxes"
    ann_path = base / "annotations" / "instances_test.json"
    if not ann_path.exists():
        return {"available": False, "reason": "detector dataset not downloaded"}
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    anns: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        anns.setdefault(ann["image_id"], []).append(ann)
    ious, methods = [], Counter()
    for image in data["images"][:limit]:
        path = base / "test" / image["file_name"]
        if not path.exists():
            # file_name may already include the split folder
            candidates = list(base.rglob(image["file_name"]))
            if not candidates:
                continue
            path = candidates[0]
        rgb = load_rgb_path(path)
        h, w = rgb.shape[:2]
        _, info = detect_and_align(rgb)
        methods[info["method"]] += 1
        poly = np.asarray(info["polygon_normalised"], dtype=float)
        x1, y1 = poly.min(axis=0) * [w, h]
        x2, y2 = poly.max(axis=0) * [w, h]
        best = 0.0
        for ann in anns.get(image["id"], []):
            gx, gy, gw, gh = ann["bbox"]
            ix1, iy1 = max(x1, gx), max(y1, gy)
            ix2, iy2 = min(x2, gx + gw), min(y2, gy + gh)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (x2 - x1) * (y2 - y1) + gw * gh - inter
            best = max(best, inter / union if union > 0 else 0.0)
        ious.append(best)
    if not ious:
        return {"available": False, "reason": "no detector images found"}
    ious = np.asarray(ious)
    return {"available": True, "images": int(len(ious)),
            "mean_best_iou": round(float(ious.mean()), 4),
            "iou_at_least_0.5_rate": round(float((ious >= 0.5).mean()), 4),
            "methods": dict(methods)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ocr", action="store_true", help="skip OCR branch in screening")
    ap.add_argument("--detector-limit", type=int, default=140)
    args = ap.parse_args()
    started = time.time()

    cache = build_cache()
    z = projected(cache)
    entries, groups = cache["entries"], by_product(cache)
    print(f"embedding backend: {cache['embedder'].backend_id}; images={len(entries)}")

    metrics: dict = {
        "embedding_backend": cache["embedder"].backend_id,
        "dataset": {k: cache["manifest"][k] for k in ("source", "source_url")},
        "products": len(groups), "images": len(entries),
        "split_products": dict(Counter(entries[idxs[0]]["split"] for idxs in groups.values())),
        "recognition": {}, "episodic_10way_test": {},
    }
    for split in ("base", "validation", "test"):
        metrics["recognition"][split] = {
            f"{shots}-shot": recognition(z, entries, groups, split, shots)
            for shots in (1, 3, 5)}
        print(split, {k: v.get("top1") for k, v in metrics["recognition"][split].items()})
    for shots in (1, 3, 5):
        metrics["episodic_10way_test"][f"{shots}-shot"] = episodic_10way(z, entries, groups, shots)

    print("screening: validation rows (fusion calibration) ...")
    val_rows = screening_rows(cache, z, "validation", use_ocr=not args.no_ocr)
    print("screening: test rows ...")
    test_rows = screening_rows(cache, z, "test", use_ocr=not args.no_ocr)

    model = fit_fusion(val_rows, FEATURES)
    x_test = np.asarray([[r[f] for f in FEATURES] for r in test_rows], dtype=float)
    test_scores = model.predict_proba(x_test)[:, 1]
    # Ship a constrained version: risk weights cannot be negative and a
    # zero-risk pack must score below the refer threshold. Validation
    # genuine rows never approach zero risk (different designs per class),
    # so the raw intercept would flag even an exact match.
    fusion = {
        "intercept": round(min(float(model.intercept_[0]), -1.2), 6),
        "weights": {f: round(max(float(w), 0.0), 6)
                    for f, w in zip(FEATURES, model.coef_[0])},
        "thresholds": {"refer": 0.30, "strong": 0.70},
        "calibrated_on": f"validation products ({len(val_rows)} genuine+simulated rows)",
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "fusion.json").write_text(json.dumps(fusion, indent=2))
    metrics["fusion"] = fusion
    metrics["screening_test"] = screening_metrics(test_rows, test_scores)

    # Ablations: retrain on validation without one branch at a time.
    metrics["ablations_test_auroc"] = {}
    for name, feats in [("full", FEATURES),
                        ("without_ocr", ["visual_risk", "knn_risk", "anomaly_score", "margin_risk"]),
                        ("without_anomaly", ["visual_risk", "knn_risk", "ocr_mismatch", "margin_risk"]),
                        ("visual_only", ["visual_risk", "knn_risk", "margin_risk"])]:
        m = fit_fusion(val_rows, feats)
        s = m.predict_proba(np.asarray([[r[f] for f in feats] for r in test_rows], dtype=float))[:, 1]
        metrics["ablations_test_auroc"][name] = round(
            float(roc_auc_score([r["label"] for r in test_rows], s)), 4)

    # Metadata-only shortcut baseline (image size only).
    def meta(rows):
        return np.asarray([[r["width"], r["height"], r["width"] * r["height"]] for r in rows], dtype=float)
    meta_model = LogisticRegression(max_iter=1000).fit(meta(val_rows), [r["label"] for r in val_rows])
    meta_scores = meta_model.predict_proba(meta(test_rows))[:, 1]
    metrics["metadata_only_baseline_auroc"] = round(
        float(roc_auc_score([r["label"] for r in test_rows], meta_scores)), 4)

    genuine_test = [r for r in test_rows if r["label"] == 0]
    metrics["ocr_genuine_test"] = {
        "queries": len(genuine_test),
        "text_found_rate": round(float(np.mean([bool(r["ocr_text"].strip()) for r in genuine_test])), 4)
        if genuine_test else 0.0,
        "mean_ocr_mismatch": round(float(np.mean([r["ocr_mismatch"] for r in genuine_test])), 4)
        if genuine_test else None,
    }
    metrics["detector_audit"] = detector_audit(args.detector_limit)
    metrics["quality_gate_pass_rate"] = round(
        float(np.mean([q["ok"] for q in cache["qualities"]])), 4)
    metrics["detection_methods"] = dict(Counter(d["method"] for d in cache["detections"]))
    metrics["evaluation_seconds"] = round(time.time() - started, 1)

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ROOT / "reports" / "screening_rows.json").write_text(
        json.dumps({"validation": val_rows, "test": test_rows}, indent=2))
    write_markdown(metrics)
    print(json.dumps({k: metrics[k] for k in
                      ("recognition", "episodic_10way_test", "screening_test",
                       "ablations_test_auroc", "metadata_only_baseline_auroc",
                       "detector_audit")}, indent=2))
    return 0


def write_markdown(m: dict) -> None:
    lines = [
        "# PharmaLens — Evaluation Report", "",
        f"- Embedding backend: `{m['embedding_backend']}`",
        f"- Dataset: {m['dataset']['source']}",
        f"- Products: {m['products']} · Images: {m['images']} · Splits (products): {m['split_products']}",
        "- Split is by product: test products are unseen during head training and fusion calibration.",
        "- Simulated counterfeits are labelled alterations of genuine photos, reported separately; "
        "they are not real falsified packs.", "",
        "## Few-shot recognition (full catalogue of the split)", "",
        "| Split | Shots | Products | Queries | Top-1 | 95% CI | Top-5 | Macro-F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for split, shots in m["recognition"].items():
        for shot, r in shots.items():
            if r.get("products"):
                lines.append(f"| {split} | {shot} | {r['products']} | {r['queries']} | "
                             f"{r['top1']:.3f} | {r['top1_ci95']} | {r['top5']:.3f} | {r['macro_f1']:.3f} |")
    lines += ["", "## 10-way episodic recognition (test products)", "",
              "| Shots | Way | Episodes | Top-1 |", "|---|---|---|---|"]
    for shot, r in m["episodic_10way_test"].items():
        lines.append(f"| {shot} | {r['way']} | {r['episodes']} | {r['top1']:.3f} |")
    s = m["screening_test"]
    lines += ["", "## Counterfeit screening (test products, simulated alterations)", "",
              f"- Genuine queries: {s['n_genuine']} · Simulated: {s['n_simulated']}",
              f"- AUROC: **{s['auroc']:.3f}** · AUPRC: **{s['auprc']:.3f}**",
              f"- Recall at 5% false-alarm rate: **{s['recall_at_5pct_false_alarm']:.3f}**",
              f"- Abstain rate (weak visual evidence): {s['abstain_rate_weak_visual']:.3f}",
              f"- Metadata-only baseline AUROC: {m['metadata_only_baseline_auroc']:.3f} "
              "(near 0.5 means no file-property shortcut)", "",
              "| Alteration | n | Mean suspicion | Flagged ≥0.30 |", "|---|---|---|---|"]
    for kind, r in s["by_kind"].items():
        lines.append(f"| {kind} | {r['n']} | {r['mean_suspicion']:.3f} | {r['flagged_rate_at_0.30']:.3f} |")
    lines += ["", "## Ablations (test AUROC)", ""]
    for name, value in m["ablations_test_auroc"].items():
        lines.append(f"- {name}: {value:.3f}")
    d = m["detector_audit"]
    lines += ["", "## Pack detection audit (Medication Boxes COCO)", ""]
    if d.get("available"):
        lines.append(f"- Images: {d['images']} · Mean best IoU: {d['mean_best_iou']:.3f} · "
                     f"IoU ≥ 0.5 rate: {d['iou_at_least_0.5_rate']:.3f} · Methods: {d['methods']}")
    else:
        lines.append(f"- Not available: {d.get('reason')}")
    lines += ["", "## OCR (genuine test queries)", "",
              f"- Text found rate: {m['ocr_genuine_test']['text_found_rate']:.3f} · "
              f"Mean OCR mismatch: {m['ocr_genuine_test']['mean_ocr_mismatch']}",
              f"- Quality-gate pass rate on dataset images: {m['quality_gate_pass_rate']:.3f}",
              f"- Detection methods on dataset images: {m['detection_methods']}", "",
              "## Honest limitations", "",
              "- The public dataset is smaller than the 60-product / 1,500-image pharmacy "
              "collection proposed in the methodology; results are a working baseline, not "
              "the final field evaluation.",
              "- Counterfeits are simulated alterations, not legally supplied falsified packs.",
              "- The system never declares a pack genuine; a pharmacist makes the final decision.", ""]
    (ROOT / "reports" / "EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
