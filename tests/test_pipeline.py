import numpy as np
import pytest

from app.catalogue import Catalogue
from app.demo_data import DEMO_PRODUCTS, make_pack
from app.features import Embedder, print_distance, print_features
from app.fusion import decide, suspicion
from app.ocr import extract_fields, field_verification, levenshtein
from app.pipeline import detect_and_align, quality_check, simulate_counterfeit
from app.service import PharmaLensService


def test_quality_and_alignment():
    img = make_pack(DEMO_PRODUCTS[0], variant=0)
    q = quality_check(img)
    assert q["ok"] and q["width"] == 720
    aligned, info = detect_and_align(img)
    assert aligned.shape == (384, 384, 3)
    assert info["crop_size"] == [384, 384, 3]
    assert len(info["polygon_normalised"]) == 4


def test_embedding_is_256d_and_normalised():
    emb = Embedder()
    aligned, _ = detect_and_align(make_pack(DEMO_PRODUCTS[1], variant=1))
    vec = emb.embed(aligned)
    assert vec.shape == (256,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4


def test_print_distance_detects_recolour():
    aligned, _ = detect_and_align(make_pack(DEMO_PRODUCTS[0], variant=0))
    altered = simulate_counterfeit(make_pack(DEMO_PRODUCTS[0], variant=0),
                                   "recolour", np.random.default_rng(3))
    aligned_alt, _ = detect_and_align(altered)
    same = print_distance(print_features(aligned), [print_features(aligned)])
    diff = print_distance(print_features(aligned_alt), [print_features(aligned)])
    assert same < 0.05
    assert diff > same


def test_ocr_field_extraction_and_verification():
    fields = extract_fields("Novapain 500mg Batch NV2401 EXP 12/2028")
    assert fields == {"strength": "500mg", "expiry": "12/2028", "batch": "NV2401"}
    product = {"name": "Novapain 500mg", "strength": "500mg",
               "batch": "NV2401", "expiry": "12/2028"}
    good = field_verification("NOVAPAIN 500MG", fields, product)
    bad = field_verification("NOVAPAIN 250MG",
                             {"strength": "250mg", "batch": None, "expiry": None}, product)
    assert good["mismatch_score"] < bad["mismatch_score"]
    assert levenshtein("paracetamol", "paracetmol") == 1


def test_fusion_thresholds():
    low = suspicion({"visual_risk": 0.0, "anomaly_score": 0.0,
                     "ocr_mismatch": 0.0, "margin_risk": 0.0})
    high = suspicion({"visual_risk": 1.0, "anomaly_score": 1.0,
                      "ocr_mismatch": 1.0, "margin_risk": 1.0})
    assert low < 0.30 < high
    assert decide(low, None)["decision"] == "no_flag"
    assert decide(0.5, None)["decision"] == "refer"
    assert decide(0.9, None)["decision"] == "do_not_sell"
    assert decide(0.1, "quality_gate:blurry")["decision"] == "abstain"


def test_enrol_and_identify_demo_pack(tmp_path):
    catalogue = Catalogue(path=tmp_path / "cat.json", embedder=Embedder())
    for product in DEMO_PRODUCTS[:3]:
        meta = {k: v for k, v in product.items() if k not in ("colour", "accent")}
        catalogue.enrol(meta, [make_pack(product, variant=v) for v in range(3)])
    service = PharmaLensService(catalogue)
    result = service.identify(make_pack(DEMO_PRODUCTS[0], variant=9),
                              run_ocr_branch=False)
    assert result["status"] == "ok"
    assert result["top5"][0]["name"] == DEMO_PRODUCTS[0]["name"]
    assert 0.0 <= result["suspicion_score"] <= 1.0
    assert result["decision"]["decision"] in {"no_flag", "refer", "abstain", "do_not_sell"}


def test_enrol_rejects_wrong_photo_count(tmp_path):
    catalogue = Catalogue(path=tmp_path / "cat.json", embedder=Embedder())
    with pytest.raises(ValueError):
        catalogue.enrol({"name": "X"}, [])
    with pytest.raises(ValueError):
        catalogue.enrol({"name": "X"}, [make_pack(DEMO_PRODUCTS[0])] * 6)


def test_simulated_alterations_all_run():
    img = make_pack(DEMO_PRODUCTS[2], variant=0)
    for kind in ("recolour", "logo_shift", "print_degrade", "expiry_alter", "spelling_patch"):
        out = simulate_counterfeit(img, kind, np.random.default_rng(1))
        assert out.shape == img.shape
        assert not np.array_equal(out, img)
