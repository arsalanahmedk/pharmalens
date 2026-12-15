# PharmaLens — Evaluation Report

- Embedding backend: `dinov2-vits14-onnx+trained-head-833321d8`
- Dataset: medicine strip dataset (Amir Br, Kaggle, MIT licence)
- Products: 47 · Images: 267 · Splits (products): {'validation': 10, 'test': 9, 'base': 28}
- Split is by product: test products are unseen during head training and fusion calibration.
- Simulated counterfeits are labelled alterations of genuine photos, reported separately; they are not real falsified packs.

## Few-shot recognition (full catalogue of the split)

| Split | Shots | Products | Queries | Top-1 | 95% CI | Top-5 | Macro-F1 |
|---|---|---|---|---|---|---|---|
| base | 1-shot | 28 | 2240 | 0.919 | [0.9071, 0.9308] | 1.000 | 0.918 |
| base | 3-shot | 28 | 2240 | 0.990 | [0.9862, 0.9938] | 1.000 | 0.990 |
| base | 5-shot | 15 | 680 | 0.994 | [0.9882, 0.9985] | 1.000 | 0.995 |
| validation | 1-shot | 10 | 800 | 0.484 | [0.45, 0.5175] | 0.877 | 0.457 |
| validation | 3-shot | 10 | 800 | 0.672 | [0.6425, 0.705] | 0.960 | 0.657 |
| validation | 5-shot | 7 | 400 | 0.802 | [0.7625, 0.845] | 0.990 | 0.755 |
| test | 1-shot | 9 | 720 | 0.471 | [0.4347, 0.5083] | 0.908 | 0.468 |
| test | 3-shot | 9 | 720 | 0.628 | [0.5917, 0.6639] | 0.986 | 0.632 |
| test | 5-shot | 4 | 200 | 0.885 | [0.835, 0.925] | 1.000 | 0.872 |

## 10-way episodic recognition (test products)

| Shots | Way | Episodes | Top-1 |
|---|---|---|---|
| 1-shot | 9 | 300 | 0.442 |
| 3-shot | 9 | 300 | 0.617 |
| 5-shot | 4 | 300 | 0.843 |

## Counterfeit screening (test products, simulated alterations)

- Genuine queries: 18 · Simulated: 90
- AUROC: **0.525** · AUPRC: **0.854**
- Recall at 5% false-alarm rate: **0.022**
- Abstain rate (weak visual evidence): 0.491
- Metadata-only baseline AUROC: 0.500 (near 0.5 means no file-property shortcut)

| Alteration | n | Mean suspicion | Flagged ≥0.30 |
|---|---|---|---|
| genuine | 18 | 0.505 | 1.000 |
| recolour | 18 | 0.512 | 1.000 |
| logo_shift | 18 | 0.518 | 1.000 |
| print_degrade | 18 | 0.511 | 1.000 |
| expiry_alter | 18 | 0.513 | 1.000 |
| spelling_patch | 18 | 0.479 | 1.000 |

## Ablations (test AUROC)

- full: 0.525
- without_ocr: 0.529
- without_anomaly: 0.511
- visual_only: 0.524

## Pack detection audit (Medication Boxes COCO)

- Images: 68 · Mean best IoU: 0.214 · IoU ≥ 0.5 rate: 0.132 · Methods: {'opencv-contour': 29, 'centre-crop-fallback': 36, 'yolo11n:book': 3}

## OCR (genuine test queries)

- Text found rate: 0.889 · Mean OCR mismatch: 0.5059
- Quality-gate pass rate on dataset images: 0.513
- Detection methods on dataset images: {'opencv-contour': 237, 'yolo11n:book': 12, 'centre-crop-fallback': 16, 'yolo11n:bottle': 2}

## Honest limitations

- The public dataset is smaller than the 60-product / 1,500-image pharmacy collection proposed in the methodology; results are a working baseline, not the final field evaluation.
- Counterfeits are simulated alterations, not legally supplied falsified packs.
- The system never declares a pack genuine; a pharmacist makes the final decision.
