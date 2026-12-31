from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from starlette.concurrency import run_in_threadpool

from .catalogue import Catalogue
from .demo_data import DEMO_PRODUCTS, make_pack
from .ocr import warm_up as ocr_warm_up
from .pipeline import load_rgb, simulate_counterfeit
from .service import PharmaLensService
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"

app = FastAPI(title="PharmaLens", version="1.0.0",
              description="Few-shot recognition and counterfeit screening of medicine packaging.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

catalogue = Catalogue()
service = PharmaLensService(catalogue)


def _warm_up() -> None:
    """Pay model/session initialisation in the background at startup so
    the first identify after a cold start does not.  Render free tier
    still sleeps when idle; this only removes the per-request init cost
    once the instance is awake."""
    try:
        catalogue._matrix()
        catalogue.embedder.embed(np.full((384, 384, 3), 255, dtype=np.uint8))
        ocr_warm_up()
    except Exception:
        pass


import threading

threading.Thread(target=_warm_up, name="pharmalens-warmup", daemon=True).start()


async def _read_images(files: list[UploadFile]):
    images = []
    for f in files:
        data = await f.read()
        if not data:
            raise HTTPException(400, f"empty file: {f.filename}")
        if len(data) > 15 * 1024 * 1024:
            raise HTTPException(413, "image larger than 15 MB")
        try:
            images.append(load_rgb(data))
        except Exception:
            raise HTTPException(400, f"could not decode image: {f.filename}")
    return images


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "favicon.png", media_type="image/png")


@app.get("/health")
def health():
    return {"status": "ok", "service": "PharmaLens",
            "embedding_backend": catalogue.embedder.backend_id,
            "catalogue_backend": catalogue.data.get("embedding_backend"),
            "backend_matches": catalogue.backend_matches,
            "products_enrolled": len(catalogue.products())}


@app.get("/catalogue")
def get_catalogue():
    return {"embedding_backend": catalogue.data.get("embedding_backend"),
            "products": catalogue.summary()}


@app.post("/enrol")
async def enrol(files: list[UploadFile] = File(...),
                name: str = Form(...), generic: str = Form(""),
                strength: str = Form(""), manufacturer: str = Form(""),
                pack_type: str = Form("box"), batch: str = Form(""),
                expiry: str = Form("")):
    if not (1 <= len(files) <= 5):
        raise HTTPException(400, "enrolment needs 1 to 5 reference photos")
    images = await _read_images(files)
    meta = {"name": name.strip(), "generic": generic, "strength": strength,
            "manufacturer": manufacturer, "pack_type": pack_type,
            "batch": batch, "expiry": expiry, "source": "user-enrolled"}
    if not meta["name"]:
        raise HTTPException(400, "product name is required")
    try:
        record = catalogue.enrol(meta, images)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"enrolled": record, "products_enrolled": len(catalogue.products())}


@app.post("/identify")
async def identify(file: UploadFile = File(...)):
    images = await _read_images([file])
    if not catalogue.backend_matches and catalogue.products():
        raise HTTPException(409, "Catalogue was built with a different embedding backend; "
                                 "rebuild it with scripts/build_catalogue.py or re-enrol products.")
    # Blocking CPU work off the event loop, so /health stays responsive.
    return JSONResponse(await run_in_threadpool(service.identify, images[0]))


@app.delete("/catalogue/{product_id}")
def delete_product(product_id: str):
    if catalogue.remove(product_id):
        return {"removed": product_id, "products_enrolled": len(catalogue.products())}
    raise HTTPException(404, "product not found")


@app.post("/demo/seed")
def demo_seed():
    """Enrol six fictional demo packs so the UI works with no dataset."""
    enrolled = []
    for product in DEMO_PRODUCTS:
        meta = {k: v for k, v in product.items() if k not in ("colour", "accent")}
        meta["source"] = "fictional-demo"
        images = [make_pack(product, variant=v) for v in range(3)]
        enrolled.append(catalogue.enrol(meta, images))
    return {"enrolled": enrolled, "products_enrolled": len(catalogue.products())}


@app.get("/demo/sample/{index}")
def demo_sample(index: int, altered: str = ""):
    if not (0 <= index < len(DEMO_PRODUCTS)):
        raise HTTPException(404, "sample not found")
    img = make_pack(DEMO_PRODUCTS[index], variant=7)
    if altered:
        try:
            img = simulate_counterfeit(img, altered, np.random.default_rng(7))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")
