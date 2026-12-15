@echo off
cd /d %~dp0
if not exist .venv (
  py -m venv .venv
  .venv\Scripts\pip install --upgrade pip
  .venv\Scripts\pip install -r requirements.txt
)
if not exist models\dinov2-small.onnx (
  .venv\Scripts\python scripts\download_models.py
)
echo PharmaLens: http://127.0.0.1:8000
.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
