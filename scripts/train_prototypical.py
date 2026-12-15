#!/usr/bin/env python3
"""Train the 256-d projection head with episodic prototypical episodes.

The DINOv2 backbone stays frozen (ONNX); only the linear head on top of its
384-d CLS embedding is trained, on the *base* products only, exactly as the
methodology prescribes (10-way, 5-shot, prototype cross-entropy, AdamW-style
weight decay, early stopping on validation macro accuracy).  The head is
saved only if it beats the seeded projection on validation products.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from common import build_cache, by_product  # noqa: E402
from app.features import EMBED_DIM, l2  # noqa: E402


def normalise_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def evaluate_split(raw: np.ndarray, entries: list[dict], groups: dict[str, list[int]],
                   split: str, w: np.ndarray, shots: int = 5, seed: int = 123) -> float:
    rng = np.random.default_rng(seed)
    products = [pid for pid, idxs in groups.items()
                if entries[idxs[0]]["split"] == split and len(idxs) > shots]
    if not products:
        return 0.0
    z = normalise_rows(raw @ w)
    correct = total = 0
    for _ in range(30):
        protos, queries, labels = [], [], []
        for label, pid in enumerate(products):
            idxs = list(groups[pid])
            rng.shuffle(idxs)
            protos.append(l2(z[idxs[:shots]].mean(axis=0)))
            for qi in idxs[shots:shots + 2]:
                queries.append(z[qi]); labels.append(label)
        sims = np.stack(queries) @ np.stack(protos).T
        correct += int((sims.argmax(axis=1) == np.asarray(labels)).sum())
        total += len(labels)
    return correct / max(total, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--way", type=int, default=10)
    ap.add_argument("--shots", type=int, default=3, help="support size per training episode; 3 lets all base products with >=4 photos train (5-shot is still evaluated)")
    ap.add_argument("--queries", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--force-save", action="store_true")
    args = ap.parse_args()

    cache = build_cache()
    raw, entries = cache["raw"], cache["entries"]
    groups = by_product(cache)
    base = [pid for pid, idxs in groups.items()
            if entries[idxs[0]]["split"] == "base" and len(idxs) >= args.shots + 1]
    print(f"base products for episodic training: {len(base)}; raw dim={raw.shape[1]}")
    if len(base) < args.way:
        print("not enough base products", file=sys.stderr)
        return 2

    rng = np.random.default_rng(42)
    w = (rng.standard_normal((raw.shape[1], EMBED_DIM), dtype=np.float32)
         / np.sqrt(raw.shape[1])).astype(np.float64)
    # Start from the same seeded projection the app uses without a head.
    rng0 = np.random.default_rng(42)
    w = (rng0.standard_normal((raw.shape[1], EMBED_DIM)) / np.sqrt(raw.shape[1])).astype(np.float64)

    before = evaluate_split(raw, entries, groups, "validation", w.astype(np.float32))
    print(f"validation top-1 before training: {before:.4f}")

    m = np.zeros_like(w); v = np.zeros_like(w)
    tau = 10.0
    best_w, best_val = w.copy(), before
    for episode in range(1, args.episodes + 1):
        chosen = rng.choice(base, size=args.way, replace=False)
        support_idx, query_idx, labels = [], [], []
        for label, pid in enumerate(chosen):
            idxs = list(groups[pid]); rng.shuffle(idxs)
            support_idx.append(idxs[:args.shots])
            for qi in idxs[args.shots:args.shots + args.queries]:
                query_idx.append(qi); labels.append(label)
        support_idx = np.asarray(support_idx)          # way x shots
        x_support = raw[support_idx.reshape(-1)].astype(np.float64)
        x_query = raw[query_idx].astype(np.float64)
        labels = np.asarray(labels)

        y_support = x_support @ w
        z_support = normalise_rows(y_support).reshape(args.way, args.shots, -1)
        proto_raw = z_support.mean(axis=1)
        proto_norm = np.maximum(np.linalg.norm(proto_raw, axis=1, keepdims=True), 1e-12)
        protos = proto_raw / proto_norm
        y_query = x_query @ w
        z_query = normalise_rows(y_query)
        logits = tau * (z_query @ protos.T)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
        loss = -float(np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-12)).mean())

        dlogits = probs.copy()
        dlogits[np.arange(len(labels)), labels] -= 1.0
        dlogits /= len(labels)
        dz_query = tau * (dlogits @ protos)
        dprotos = tau * (dlogits.T @ z_query)
        dproto_raw = (dprotos - protos * np.sum(dprotos * protos, axis=1, keepdims=True)) / proto_norm
        dz_support = np.repeat((dproto_raw / args.shots)[:, None, :], args.shots, axis=1).reshape(-1, EMBED_DIM)

        def unnormalise_grad(z, y, dz):
            yn = np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
            return (dz - z * np.sum(dz * z, axis=1, keepdims=True)) / yn

        dy_query = unnormalise_grad(z_query, y_query, dz_query)
        dy_support = unnormalise_grad(z_support.reshape(-1, EMBED_DIM), y_support, dz_support)
        grad = x_query.T @ dy_query + x_support.T @ dy_support + 1e-4 * w

        # AdamW
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        m_hat = m / (1 - 0.9 ** episode)
        v_hat = v / (1 - 0.999 ** episode)
        lr = args.lr * 0.5 * (1 + np.cos(np.pi * episode / args.episodes))
        w -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if episode % 100 == 0 or episode == args.episodes:
            val = evaluate_split(raw, entries, groups, "validation", w.astype(np.float32))
            print(f"episode {episode:4d} loss={loss:.4f} validation top-1={val:.4f}")
            if val > best_val:
                best_val, best_w = val, w.copy()

    print(f"validation top-1: seeded={before:.4f} best trained={best_val:.4f}")
    report = {"base_products": len(base), "episodes": args.episodes,
              "way": args.way, "shots": args.shots,
              "validation_top1_seeded": round(before, 4),
              "validation_top1_trained": round(best_val, 4),
              "saved": bool(best_val > before or args.force_save)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "training.json").write_text(json.dumps(report, indent=2))
    if best_val > before or args.force_save:
        out = ROOT / "models" / "projection.npz"
        np.savez(out, W=best_w.astype(np.float32))
        print("saved trained projection head:", out)
    else:
        print("trained head did not beat the seeded projection; keeping seeded projection")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
