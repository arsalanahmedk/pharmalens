"""Enrol Tunisian boxes rejected only by the blur gate.

Tunisian images are flat product renders on white backgrounds, so their
Laplacian variance is naturally low (median ~10.8) even when perfectly
sharp. Re-check them with a render-appropriate threshold and enrol the
missing products into the existing catalogue.
"""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
from app.catalogue import Catalogue, slugify
from app.features import Embedder
from app.pipeline import load_rgb_path
from scripts.build_big_catalogue import clean_name, phash

def main():
    cat = Catalogue(ROOT / "data" / "catalogue.json")
    assert cat.backend_matches, cat.data.get("embedding_backend")
    existing = {p["product_id"] for p in cat.products()}
    seen_md5, seen_hashes = set(), []
    added, rejected = 0, {}
    save = cat.save
    cat.save = lambda: None
    for path in sorted((ROOT / "data/raw/tunisian_boxes/images").glob("*.png")):
        pid = "tn-" + slugify(path.stem)
        if pid in existing:
            continue
        try:
            img = load_rgb_path(path)
        except Exception:
            rejected["corrupt"] = rejected.get("corrupt", 0) + 1; continue
        h, w = img.shape[:2]
        if min(h, w) < 100 or not (0.15 <= w / h <= 6.0):
            rejected["bad_size_or_aspect"] = rejected.get("bad_size_or_aspect", 0) + 1; continue
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in seen_md5:
            rejected["exact_duplicate"] = rejected.get("exact_duplicate", 0) + 1; continue
        ph = phash(img)
        if any(bin(ph ^ other).count("1") <= 4 for other in seen_hashes):
            rejected["near_duplicate"] = rejected.get("near_duplicate", 0) + 1; continue
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 2:
            rejected["too_blurry"] = rejected.get("too_blurry", 0) + 1; continue
        seen_md5.add(digest); seen_hashes.append(ph)
        name, strength = clean_name(path.stem)
        cat.enrol({"product_id": pid, "name": name, "strength": strength,
                   "pack_type": "box",
                   "source": "tunisian-medicine-boxes (Hugging Face, MIT)"}, [img])
        existing.add(pid); added += 1
        if added % 50 == 0: print("added", added, flush=True)
    cat.save = save; cat.save()
    report_path = ROOT / "reports" / "cleaning_report.json"
    report = json.loads(report_path.read_text())
    report["products_enrolled"] = len(cat.products())
    report["products_by_source"]["tunisian-medicine-boxes (Hugging Face, MIT)"] = sum(
        1 for p in cat.products() if p.get("source", "").startswith("tunisian"))
    report["images_kept_after_cleaning"] += added
    report["tunisian_render_recheck"] = {
        "note": "flat white-background renders have naturally low Laplacian variance; rechecked with threshold 2 instead of 10",
        "added": added, "still_rejected": rejected}
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"added": added, "still_rejected": rejected,
                      "total_products": len(cat.products())}, indent=2))

if __name__ == "__main__":
    main()
