import io

from fastapi.testclient import TestClient
from PIL import Image

from app.demo_data import DEMO_PRODUCTS, make_pack
from app.main import app

client = TestClient(app)


def _jpeg(img) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_health_and_frontend():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200
    assert "Pharma" in page.text


def test_demo_seed_enrol_identify_flow():
    r = client.post("/demo/seed")
    assert r.status_code == 200
    assert r.json()["products_enrolled"] >= 6

    sample = client.get("/demo/sample/0")
    assert sample.status_code == 200
    r = client.post("/identify", files={"file": ("q.jpg", sample.content, "image/jpeg")})
    assert r.status_code == 200
    data = r.json()
    assert data["top5"], data
    assert data["suspicion_score"] is not None
    assert "never declares a pack genuine" in data["disclaimer"]

    # Enrol a brand-new product from 2 photos, then identify a third.
    files = [("files", (f"ref{v}.jpg", _jpeg(make_pack(DEMO_PRODUCTS[3], variant=v)), "image/jpeg"))
             for v in (20, 21)]
    r = client.post("/enrol", files=files,
                    data={"name": "Testmol 250mg", "generic": "Amoxicillin",
                          "strength": "250mg", "pack_type": "box"})
    assert r.status_code == 200, r.text
    r = client.post("/identify",
                    files={"file": ("q.jpg", _jpeg(make_pack(DEMO_PRODUCTS[3], variant=22)),
                                    "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["top5"][0]["name"] in {"Testmol 250mg", DEMO_PRODUCTS[3]["name"]}


def test_identify_rejects_bad_image():
    r = client.post("/identify", files={"file": ("q.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
