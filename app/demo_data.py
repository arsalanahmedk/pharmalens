from __future__ import annotations

import cv2
import numpy as np

DEMO_PRODUCTS = [
    {"name": "Novapain 500mg", "generic": "Paracetamol", "strength": "500mg",
     "manufacturer": "Nova Labs", "pack_type": "box", "batch": "NV2401", "expiry": "12/2028",
     "colour": (31, 119, 180), "accent": (255, 193, 7)},
    {"name": "Cardiopril 10mg", "generic": "Lisinopril", "strength": "10mg",
     "manufacturer": "HeartCare", "pack_type": "box", "batch": "CP1180", "expiry": "06/2028",
     "colour": (198, 40, 40), "accent": (255, 255, 255)},
    {"name": "Glycomet 850mg", "generic": "Metformin", "strength": "850mg",
     "manufacturer": "DiaPharm", "pack_type": "blister", "batch": "GM5520", "expiry": "03/2029",
     "colour": (46, 125, 50), "accent": (200, 230, 201)},
    {"name": "Amoxilane 250mg", "generic": "Amoxicillin", "strength": "250mg",
     "manufacturer": "BioGen", "pack_type": "box", "batch": "AM7731", "expiry": "09/2028",
     "colour": (106, 27, 154), "accent": (255, 213, 79)},
    {"name": "Cetrizine Plus 10mg", "generic": "Cetirizine", "strength": "10mg",
     "manufacturer": "AllerFree", "pack_type": "strip", "batch": "CT9012", "expiry": "01/2029",
     "colour": (0, 137, 123), "accent": (255, 255, 255)},
    {"name": "OmepraCare 20mg", "generic": "Omeprazole", "strength": "20mg",
     "manufacturer": "GastroMed", "pack_type": "box", "batch": "OM3345", "expiry": "11/2028",
     "colour": (239, 108, 0), "accent": (33, 33, 33)},
]


def make_pack(product: dict, variant: int = 0, size: int = 720) -> np.ndarray:
    """Fictional demo pack (no real brand artwork) for offline demonstration."""
    rng = np.random.default_rng(1000 + variant * 17 + len(product["name"]))
    img = np.full((size, size, 3), (238, 240, 242), dtype=np.uint8)
    # Counter texture / clutter.
    for _ in range(260):
        x, y = int(rng.integers(0, size)), int(rng.integers(0, size))
        cv2.circle(img, (x, y), int(rng.integers(1, 4)), (222, 226, 230), -1)
    x0, y0 = int(size * 0.14), int(size * 0.12)
    x1, y1 = int(size * 0.86), int(size * 0.88)
    if variant:
        x0 += int(rng.integers(-14, 15)); y0 += int(rng.integers(-12, 13))
        x1 += int(rng.integers(-14, 15)); y1 += int(rng.integers(-12, 13))
    colour = product["colour"]; accent = product["accent"]
    cv2.rectangle(img, (x0 + 8, y0 + 10), (x1 + 8, y1 + 10), (190, 195, 200), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (252, 252, 252), -1)
    cv2.rectangle(img, (x0, y0), (x1, y0 + int(size * 0.20)), colour, -1)
    cv2.rectangle(img, (x0, y1 - int(size * 0.13)), (x1, y1), colour, -1)
    cv2.circle(img, (x0 + int(size * 0.11), y0 + int(size * 0.10)), int(size * 0.055), accent, -1)
    cv2.putText(img, "+", (x0 + int(size * 0.085), y0 + int(size * 0.125)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, colour, 4, cv2.LINE_AA)
    name = product["name"].upper()
    scale = 1.15 if len(name) < 18 else 0.92
    cv2.putText(img, name, (x0 + int(size * 0.20), y0 + int(size * 0.125)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, product["generic"], (x0 + 42, y0 + int(size * 0.34)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(img, product["strength"], (x0 + 42, y0 + int(size * 0.45)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.45, colour, 4, cv2.LINE_AA)
    cv2.putText(img, product["manufacturer"], (x0 + 42, y0 + int(size * 0.56)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 90, 90), 2, cv2.LINE_AA)
    for i in range(5):
        yy = y0 + int(size * (0.62 + i * 0.035))
        cv2.line(img, (x0 + 42, yy), (x1 - 90 - i * 28, yy), (205, 210, 215), 5)
    cv2.putText(img, f"Batch {product['batch']}", (x0 + 36, y1 - int(size * 0.075)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"EXP {product['expiry']}", (x1 - int(size * 0.30), y1 - int(size * 0.075)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    if variant:
        alpha = float(rng.uniform(0.92, 1.06)); beta = float(rng.uniform(-8, 8))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        angle = float(rng.uniform(-3, 3))
        m = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (size, size), borderValue=(238, 240, 242))
    return img
