import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Fast, deterministic tests: handcrafted embedder, no YOLO, temp catalogue.
os.environ.setdefault("PHARMALENS_EMBEDDER", "handcrafted")
os.environ.setdefault("PHARMALENS_YOLO", "0")
os.environ.setdefault("PHARMALENS_CATALOGUE", str(ROOT / "tests" / "_tmp_catalogue.json"))
