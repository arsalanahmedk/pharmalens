# Dataset

## Primary recognition dataset

**Medicine strip dataset** by Amir Br (Kaggle, MIT licence):
https://www.kaggle.com/datasets/amirbr/medicine-strip-dataset

- Real smartphone-style photos of medicine strips/boxes, one folder per medicine.
- Downloaded archive: 49.65 MB,
  SHA-256 `0b651214f215f31d8e69ef3dc7d825158067e0d2fcfe4c1e64915994223e100c`.
- Audit (`reports/dataset_audit.json`): 71 class folders; after image
  validation, minimum-size filtering and perceptual-hash near-duplicate
  removal, **47 products with at least 5 distinct photos** and
  **267 images** were selected.
- Product-wise split (seed 42): **28 base / 10 validation / 9 test**
  products (157 / 60 / 50 images). Test products are never used for
  projection-head training or fusion calibration.
- Classes are mostly generic medicine names; a class can contain more than
  one packaging design/manufacturer. Batch/expiry ground truth is not
  provided, so OCR batch/expiry exact-match cannot be measured on this set.

Reproduce:

```bash
.venv/bin/python scripts/download_dataset.py --with-detector-data
```

## Detector dataset

**Medication Boxes (Arabic / Latin)** (Hugging Face, MIT licence):
https://huggingface.co/datasets/ApyHTML19/Medication_Boxes_Arabe_Latin

- 676 images, 1,027 medicine-box instances, COCO polygons/boxes,
  train/val/test 540/68/68.
- One class only (`medicine_box`), so it is used for the pack-localisation
  IoU audit and is the fine-tuning source for `scripts/train_detector.py`.

## Shipped catalogue expansion (1-shot enrolment)

Two larger one-image-per-product datasets expand the deployed catalogue
(they cannot be used for support/query evaluation, which stays on the
47-product set above):

- **Italian OTC medicines** (`mennox/Italian-OTC-medicines`, Hugging Face,
  Apache-2.0): 718 product photos with names in `medicines.json`.
- **Tunisian Medicine Boxes** (`Malek-Messaoudi/Tunisian_Medicine_Boxes`,
  Hugging Face, MIT): 363 product photos, name/strength in filenames.

Cleaning pipeline (`scripts/build_big_catalogue.py`): decode validation,
minimum dimension 100 px, aspect-ratio check, MD5 exact-duplicate removal,
perceptual-hash near-duplicate removal, blur rejection (Laplacian
variance < 10), EXIF/GPS stripped on load, name normalisation and strength
extraction. Tunisian images are flat white-background renders whose
Laplacian variance is naturally low (median ≈ 10.8), so
`scripts/enrol_missing_tunisian.py` rechecks blur-rejected Tunisian boxes
with a render-appropriate threshold of 2.

Result (`reports/cleaning_report.json`): **1,063 products enrolled**
(71 medicine-strip + 688 Italian OTC + 304 Tunisian) from **1,306 kept
images**; rejected 132 too blurry, 85 near-duplicates, 10 exact duplicates
and 5 corrupt in the first pass, plus 56 near-duplicates and 3 blurry in
the Tunisian recheck. The catalogue stores embeddings and print
descriptors only, not the photos.

## Simulated counterfeits

No legally supplied falsified packs were available. Screening is therefore
evaluated on **labelled simulated alterations** of genuine held-out photos:
recolour, logo shift, print degradation, expiry alteration and spelling
patch (`app/pipeline.py::simulate_counterfeit`). These results are reported
separately and must not be read as real-counterfeit performance.

## Datasets considered and rejected

- Kaggle "Fake vs Real Medicine": licence/provenance unclear; Assignment 1
  warns such sets inflate scores through shortcuts.
- `dmedhi/indian-medicines`: 11,825 rows but only image URLs, about one
  image per product — no distinct support/query photos.
- `Arko007/assistive-ocr-data-acquisition`: most products have a single
  unique image — unsuitable for few-shot evaluation.
- Pharmassist (Mendeley): file download requires an OAuth token.

## Privacy

No faces are used. EXIF/GPS metadata is stripped on load
(`app/pipeline.py::load_rgb`), query images are not stored by the API, and
the catalogue stores embeddings/print descriptors, not reference photos.
