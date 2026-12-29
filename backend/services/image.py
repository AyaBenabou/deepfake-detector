"""AI-generated image detection with the team's ONNX model, explained by occlusion.

The model (``mobile_detector_int8.onnx``, trained by ``training/02_train_mobile_student_onnx``
on ``main``) is quantized to 8 bits, so it has no gradient and Grad-CAM cannot be computed.
Occlusion needs none: each region is replaced by the mean colour of the image, the model is
run again, and the change of its output is the influence of that region.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import threading
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from services.attribution import build_check, overlay, supporting_cells


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mobile_detector_int8.onnx"
IMAGE_MODEL_NAME = "Détecteur image INT8"

IMAGE_SIZE = 224
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
FAKE, REAL = 0, 1

# Verdict bands chosen by the team for this model.
REAL_THRESHOLD = 0.35
FAKE_THRESHOLD = 0.65

PATCH = 56
STRIDE = 28
CELL = STRIDE  # the map has one value per 28 px cell
MAX_PIXELS = 50_000_000
DISPLAY_SIZE = 512

LOAD_LOCK = threading.Lock()


class ImageDecodeError(Exception):
    """Raised when an uploaded image cannot be decoded."""


class ImageModelUnavailableError(Exception):
    """Raised when the image model is missing or cannot be loaded."""


def image_model_path() -> Path | None:
    return MODEL_PATH if MODEL_PATH.is_file() else None


@lru_cache(maxsize=1)
def _load_session() -> ort.InferenceSession:
    if image_model_path() is None:
        raise ImageModelUnavailableError(f"Modèle image manquant : {MODEL_PATH.name}")
    try:
        return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ImageModelUnavailableError(f"Impossible de charger {MODEL_PATH.name}.") from exc


def load_session() -> ort.InferenceSession:
    with LOAD_LOCK:
        return _load_session()


def fake_margin(session: ort.InferenceSession, pixels: np.ndarray) -> float:
    """Logit(fake) - logit(real) for one [224, 224, 3] image in [0, 1].

    Images are scored one by one: dynamic quantization makes a score depend on its batch.
    """
    tensor = ((pixels - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    logits = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
    return float(logits[FAKE] - logits[REAL])


def _probability(margin: float) -> float:
    return float(1.0 / (1.0 + np.exp(-margin)))


def occlusion_map(session: ort.InferenceSession, pixels: np.ndarray, margin: float) -> np.ndarray:
    """Influence of each cell: mean drop of the margin over the patches hiding it."""
    size = IMAGE_SIZE // CELL
    span = PATCH // CELL
    total = np.zeros((size, size))
    count = np.zeros((size, size))
    fill = pixels.mean(axis=(0, 1))
    for row in range(size - span + 1):
        for column in range(size - span + 1):
            hidden = pixels.copy()
            hidden[row * CELL : row * CELL + PATCH, column * CELL : column * CELL + PATCH] = fill
            drop = margin - fake_margin(session, hidden)
            total[row : row + span, column : column + span] += drop
            count[row : row + span, column : column + span] += 1
    return total / count


def _open_image(path: str | Path) -> Image.Image:
    try:
        with Image.open(path) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ImageDecodeError("Image trop grande : 50 mégapixels maximum.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except ImageDecodeError:
        raise
    except Exception as exc:
        raise ImageDecodeError("Impossible de décoder cette image. Utilisez un fichier JPG, PNG ou WEBP.") from exc


def _score_to_label(score: float) -> str:
    if score >= FAKE_THRESHOLD:
        return "probablement généré"
    if score <= REAL_THRESHOLD:
        return "probablement réel"
    return "incertain"


def predict_image(path: str | Path) -> dict[str, Any]:
    session = load_session()
    image = _open_image(path)
    resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0

    margin = fake_margin(session, pixels)
    score = _probability(margin)
    towards_ai = score >= 0.5
    influence = occlusion_map(session, pixels, margin)

    cells = supporting_cells(influence, towards_ai)
    masked = pixels.copy()
    masked[np.kron(cells, np.ones((CELL, CELL), dtype=bool))] = pixels.mean(axis=(0, 1))
    score_after = _probability(fake_margin(session, masked))

    display = image.copy()
    display.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE))
    return {
        "media_type": "image",
        "score": round(score, 4),
        "label": _score_to_label(score),
        "thresholds": {"human": REAL_THRESHOLD, "ai": FAKE_THRESHOLD},
        "explication": (
            "Chaque zone de l'image a été masquée tour à tour pour mesurer son effet sur la réponse du modèle."
        ),
        "explanation": {
            "method": "occlusion",
            "unit": "log-odds",
            "heatmaps": [
                {
                    "image": overlay(np.asarray(display), influence, float(np.abs(influence).max())),
                    "width": display.width,
                    "height": display.height,
                }
            ],
            "check": build_check(score, score_after, cells, towards_ai),
        },
        "width": image.width,
        "height": image.height,
        "models": {IMAGE_MODEL_NAME: round(score, 4)},
    }
