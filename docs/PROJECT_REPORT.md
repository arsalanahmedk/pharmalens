# PharmaLens — Project Report

**Few-Shot Recognition and Counterfeit Screening of Medicine Packaging
from Smartphone Photos**

- **Students:** Arsalan Ahmed (B23F0001AI019), Mian Umer (B23F0001AI041)
- **Instructor:** Syed Hassan Ali Shah
- **Course:** Computer Vision
- **Architecture:** `docs/architecture.png` (Assignment 2 diagram, implemented as drawn)

## 1. Problem

Medicine boxes, strips and blisters from different brands, strengths and
manufacturers look very similar, and pharmacy staff distinguish them by eye.
Assignment 1's literature review found that existing systems either do
few-shot recognition (mostly of loose pills) or counterfeit screening for a
fixed brand list — not both together for packaging. PharmaLens combines
both: it identifies a pack from 1–5 reference photos with no retraining for
new products, verifies the printed fields with OCR, checks print/colour/
layout against genuine references, and returns Top-5 matches plus a
suspicion score in [0, 1]. It **never declares a pack genuine**; doubtful
packs are referred to the pharmacist, who makes the final decision.

## 2. System implementation

| Methodology stage | Implementation |
|---|---|
| Quality gate | EXIF stripped on load; blur (Laplacian), glare fraction, brightness and size checks; retake/abstain when unusable (`app/pipeline.py`) |
| Pack detection & alignment | OpenCV contour quadrilateral + perspective warp to 384×384×3; YOLO11n ONNX (COCO weights) proposer fallback; centre-crop last resort |
| Visual embedding | DINOv2 ViT-S/14 ONNX (384-d, Apache-2.0) → 256-d projection head |
| Episodic training | Prototypical network, 10-way episodes on base products, AdamW-style update, prototype cross-entropy, cosine LR decay; best checkpoint chosen on validation (`scripts/train_prototypical.py`) |
| Prototype matching | Product prototype = mean embedding of 1–5 reference photos; cosine distance; Top-5 output; new products enrol with no retraining (`app/catalogue.py`) |
| OCR branch | RapidOCR ONNX (PaddleOCR-family) on a CLAHE-enhanced crop; name/strength/batch/expiry extraction; Levenshtein fuzzy verification against the catalogue (`app/ocr.py`) |
| Print check | Lab a/b chroma histogram + edge/layout map + colour moments vs closest genuine reference (`app/features.py`) |
| Anomaly score | Print distance + kNN distance to the closest genuine reference embedding |
| Score fusion | Logistic regression over visual risk, kNN risk, print anomaly, OCR mismatch and margin risk; calibrated on validation products only (`app/fusion.py`, `models/fusion.json`) |
| Decision | Suspicion < 0.30 no flag · 0.30–0.70 refer to pharmacist · > 0.70 strong suspicion, do not sell · weak evidence abstain/retake |
| Serving | FastAPI (`POST /identify`, `POST /enrol`, `GET /catalogue`, `GET /health`) + English web frontend; query images are not stored; catalogue stores embeddings, not photos |

Documented substitutions: RapidOCR instead of TrOCR (offline CPU budget;
TrOCR remains the planned online branch); YOLO11n uses COCO weights as a
proposer with OpenCV as the primary alignment path
(`scripts/train_detector.py` fine-tunes it on the Medication Boxes data);
the DINOv2 ONNX export takes 224×224 input after the 384×384 alignment;
training episodes use 3-shot support so all 28 base products can train
(5-shot is still evaluated); supervised-contrastive loss is not included.

## 3. Data

Full details, licences and rejected datasets: `docs/DATASET.md`.

- **Recognition/evaluation:** Medicine strip dataset (Amir Br, Kaggle, MIT).
  After validation, near-duplicate removal and a ≥5-photo filter:
  **47 products, 267 photos**, product-wise split **28 base / 10 validation
  / 9 test**. Test products are unseen during head training and fusion
  calibration.
- **Detector audit:** Medication Boxes Arabic/Latin (Hugging Face, MIT),
  676 images / 1,027 COCO instances, one `medicine_box` class.
- **Shipped catalogue:** the strip classes plus Italian OTC medicines
  (718 photos, Apache-2.0) and Tunisian Medicine Boxes (363 photos, MIT),
  all passed through the cleaning pipeline in
  `scripts/build_big_catalogue.py` (decode check, size/aspect filter,
  MD5 exact-duplicate and perceptual-hash near-duplicate removal, blur
  rejection, EXIF stripping, name normalisation). Counts:
  `reports/cleaning_report.json`.
- **Counterfeits:** no legally supplied falsified packs were available, so
  screening uses labelled simulated alterations (recolour, logo shift,
  print degradation, expiry alteration, spelling patch), reported
  separately as the methodology requires.

## 4. Results

Full tables: `reports/EVALUATION.md`, raw numbers `reports/metrics.json`.

### Few-shot recognition (unseen test products)

| Shots | Products | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|---|
| 1 | 9 | 0.471 | 0.908 | 0.468 |
| 3 | 9 | 0.628 | 0.986 | 0.632 |
| 5 | 4 | 0.885 | 1.000 | 0.872 |

Episodic evaluation (300 episodes): 1-shot 0.442 (9-way), 3-shot 0.617
(9-way), 5-shot 0.843 (4-way — only 4 test products have ≥6 photos).
Projection-head training improved validation Top-1 from 0.760 (seeded
projection) to 0.837. Base-product accuracy (0.99 at 3/5-shot) is reported
for completeness but is not the headline: those products were seen during
head training. Against the methodology targets, 5-shot Top-1 (0.885)
meets the ≥0.85 target on the small test subset; 1-shot (0.471) does not
meet the ≥0.70 target. The main cause is label granularity: dataset
classes are generic medicine names and one class mixes several brand
designs, so a single reference photo often shows a different design than
the query.

### Counterfeit screening (simulated alterations, test products)

18 genuine + 90 simulated queries, fusion calibrated on validation only:
**AUROC 0.525, AUPRC 0.854, recall at 5% false-alarm rate 0.022**
(the shipped constrained fusion — non-negative weights, capped intercept —
scores AUROC 0.534 on the same rows).
This is close to chance and does **not** meet the methodology target
(recall ≥0.90 at ≤5% false alarms). Ablations: without OCR 0.529,
without anomaly 0.511, visual-only 0.524. The metadata-only baseline is
0.500, confirming there is no file-property shortcut. Error analysis:
genuine queries of the same generic class frequently show a different
brand design than the support photos, so inter-photo variation is larger
than the simulated alteration signal; every feature moves only slightly
between genuine and altered packs. Screening needs same-design reference
photos per exact product (as in the proposed pharmacy collection) before
these numbers can be meaningful.

### Detection and OCR

- Pack localisation audit on 68 Medication Boxes test images: mean best
  IoU 0.214, IoU ≥ 0.5 on 13.2% (OpenCV contour 29, centre-crop fallback
  36, YOLO proposer 3). Multi-box shelf photos are the hard case; a
  fine-tuned detector is the fix (`scripts/train_detector.py`).
- On the primary dataset the contour path aligns 237/267 images.
- OCR found text in 88.9% of genuine test queries; batch/expiry
  exact-match cannot be measured because the public dataset has no
  batch/expiry ground truth.
- Quality gate passes 51.3% of dataset photos (many are small/blurry
  catalogue-style shots), which is why abstention exists.

### Tests

11 automated tests (`tests/`) cover quality/alignment, embedding shape,
print distance, OCR field extraction/verification, fusion thresholds,
enrol/identify, simulated alterations and the full API flow. Live API
checks (health, demo seed, genuine vs altered identify, real-photo
identify, enrolment) are recorded in the delivery notes.

## 5. Limitations and future work

1. Collect the proposed pharmacy dataset (60 exact products × ~25 photos,
   same design per product, batch/expiry labels) — this is the single
   biggest lever for both 1-shot recognition and screening.
2. Fine-tune YOLO11n on Medication Boxes + pharmacy corners; export INT8
   ONNX for on-phone inference under 2 s.
3. Add the TrOCR online branch and measure OCR character error rate
   against transcribed packs.
4. Evaluate screening on legally supplied falsified packs, reported
   separately from simulated alterations.
5. Add supervised-contrastive loss and augmentation-aware episodic
   training; report per-pack-type/phone/lighting breakdowns.

## 6. How to run

See `README.md`. Short version: `./run.sh` (Linux/macOS) or `run.bat`
(Windows), then open http://127.0.0.1:8000.
