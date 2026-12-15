# Licences and attribution

| Component | Source | Licence |
|---|---|---|
| Medicine strip dataset | Amir Br, Kaggle | MIT |
| Medication Boxes (Arabic/Latin) | ApyHTML19, Hugging Face | MIT |
| Italian OTC medicines | mennox, Hugging Face | Apache-2.0 |
| Tunisian Medicine Boxes | Malek-Messaoudi, Hugging Face | MIT |
| DINOv2 ViT-S/14 weights | Meta AI; ONNX export SpatialHub/dinov2-onnx | Apache-2.0 |
| YOLO11n weights | Ultralytics; ONNX export unileon-robotics/YOLO11-ONNX | AGPL-3.0 |
| RapidOCR / PaddleOCR models | RapidAI / PaddlePaddle | Apache-2.0 |
| FastAPI, Uvicorn, scikit-learn, OpenCV, ONNX Runtime, Pillow, NumPy | respective projects | MIT / BSD / Apache-2.0 |

The fictional demo pack artwork in `app/demo_data.py` was generated for this
project and does not reproduce any real brand packaging.

Note: because the bundled YOLO11n weights are AGPL-3.0, redistribution of
the full package should keep that licence notice. The detector is optional
(`PHARMALENS_YOLO=0` disables it; OpenCV alignment still works).
