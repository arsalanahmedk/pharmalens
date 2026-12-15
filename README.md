<p align="center">
  <img src="docs/assets/logo-lockup.png" alt="PharmaLens" width="720">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white">
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX_Runtime-CPU-005CED">
  <img alt="Tests" src="https://img.shields.io/badge/tests-11%2F11_passing-brightgreen">
  <img alt="Catalogue" src="https://img.shields.io/badge/catalogue-1%2C063_products-2dd4bf">
  <img alt="Licence" src="https://img.shields.io/badge/licence-MIT-blue">
</p>

**Few-Shot Recognition and Counterfeit Screening of Medicine Packaging
from Smartphone Photos**

Computer Vision project by **Arsalan Ahmed (B23F0001AI019)** and
**Mian Umer (B23F0001AI041)** · Instructor: **Syed Hassan Ali Shah**

PharmaLens identifies a medicine pack from one smartphone photo using only
1–5 reference photos per product (no retraining for new products), reads the
printed fields with OCR, checks print/colour/layout against genuine
references, and returns Top-5 matches with a suspicion score in [0, 1].
It **never declares a pack genuine** — it only flags or refers doubtful
packs, and the pharmacist makes the final decision.

![Architecture](docs/architecture.png)

## Quick start

Linux / macOS:

```bash
git clone https://github.com/arsalanahmedk/pharmalens.git
cd pharmalens
./run.sh
```

`run.sh` creates the virtual environment, installs dependencies and
downloads the DINOv2/YOLO11n ONNX models on first run (model weights are
not stored in git). The trained projection head, fusion calibration and
the cleaned 1,063-product catalogue are included.

Windows: double-click `run.bat`.

Then open http://127.0.0.1:8000. The shipped catalogue already contains
**1,063 cleaned products** (71 medicine-strip classes, 688 Italian OTC
products, 304 Tunisian medicine boxes); identify a pack photo against it,
search the catalogue, enrol a new product from 1–5 photos, or load the
fictional demo catalogue. Query images are not stored.

Docker:

```bash
docker build -t pharmalens .
docker run -p 8000:8000 pharmalens
```

## How it works

1. **Quality gate** — EXIF stripped, blur/glare/brightness check, retake
   request when the photo is unusable.
2. **Pack detection & alignment** — OpenCV contour quadrilateral +
   perspective warp to 384×384×3; YOLO11n ONNX proposer as fallback.
3. **Visual embedding** — DINOv2 ViT-S/14 ONNX (384-d) → 256-d projection
   head trained episodically (prototypical network) on base products.
4. **Prototype matching** — each product prototype is the mean embedding of
   its 1–5 reference photos; cosine distance gives Top-5.
5. **OCR verification** — RapidOCR (PaddleOCR-family ONNX) reads name,
   strength, batch and expiry; fields are fuzzy-matched to the catalogue.
6. **Print check** — Lab colour histogram, edge/layout and colour moments
   versus genuine references give an anomaly score.
7. **Score fusion** — logistic regression over visual risk, kNN risk,
   anomaly score, OCR mismatch and margin risk, calibrated on validation
   products only (weights constrained non-negative).
   Suspicion < 0.30: no flag · 0.30–0.70: refer to pharmacist ·
   > 0.70: strong suspicion, do not sell · weak evidence: abstain/retake.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Web frontend |
| `GET /health` | Status, embedding backend, catalogue size |
| `GET /catalogue` | Enrolled products |
| `POST /identify` | One photo → Top-5, OCR fields, suspicion, decision |
| `POST /enrol` | 1–5 reference photos + metadata → new product, no retraining |
| `DELETE /catalogue/{product_id}` | Remove a product |
| `POST /demo/seed` | Enrol six fictional demo products |
| `GET /demo/sample/{index}?altered=recolour` | Generated demo photo |

## Reproduce dataset, training and evaluation

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_models.py
.venv/bin/python scripts/download_dataset.py --with-detector-data
.venv/bin/python scripts/train_prototypical.py   # episodic head training
.venv/bin/python scripts/evaluate.py             # metrics + fusion calibration
.venv/bin/python scripts/build_big_catalogue.py  # clean + enrol 1,063 products
.venv/bin/python scripts/enrol_missing_tunisian.py  # render-aware blur recheck
.venv/bin/python -m pytest tests -q
```

Results: `reports/EVALUATION.md` and `reports/metrics.json`.
Dataset details and licences: `docs/DATASET.md`.
Full report: `docs/PROJECT_REPORT.md`.

## Honest limitations

- Few-shot evaluation uses 47 products / 267 photos with at least 5 photos
  each (28 base / 10 validation / 9 test); the shipped 1,063-product
  catalogue adds 1-shot enrolment from Italian OTC and Tunisian box photos.
  Both are smaller/different from the 60-product / ~1,500-photo pharmacy
  collection proposed in the methodology; treat metrics as a baseline.
  Headline results (unseen test products): Top-1 0.471 / 0.628 / 0.885 at
  1/3/5 shots; simulated-counterfeit screening AUROC 0.525 — close to
  chance, see `docs/PROJECT_REPORT.md` for the error analysis.
- Counterfeit screening is measured on labelled **simulated alterations**,
  not legally supplied falsified packs.
- YOLO11n uses COCO weights as a proposer; the primary alignment path is
  OpenCV. `scripts/train_detector.py` fine-tunes it on Medication Boxes.
- OCR uses RapidOCR instead of TrOCR (documented substitution; TrOCR is
  the planned online branch).
- DINOv2 ONNX export takes 224×224 input; the aligned crop is 384×384
  before backbone resizing.
