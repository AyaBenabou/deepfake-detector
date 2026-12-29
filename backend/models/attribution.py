"""Shared tools for the visual explanations (image, video frames, audio spectrograms).

The explanations use occlusion: a part of the input is hidden, the model is run again, and the
change of its output is the influence of that part. ``build_check`` then hides the most
influential parts together to verify that the result depended on them.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
from PIL import Image


AI_COLOR = np.array([214, 40, 20], dtype=np.float32)
REAL_COLOR = np.array([20, 110, 190], dtype=np.float32)
MAX_OPACITY = 0.65
MASKED_SHARE = 0.2


def overlay(rgb: np.ndarray, grid: np.ndarray, limit: float) -> str:
    """Blend a signed map over an RGB uint8 image and return it as base64 JPEG.

    Opacity is proportional to ``|value| / limit``. Images sharing the same ``limit`` can be
    compared: a weak map stays pale instead of being stretched to full intensity.
    """
    height, width = rgb.shape[:2]
    signed = cv2.resize(grid.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    signed = np.clip(signed / max(limit, 1e-9), -1.0, 1.0)[..., None]
    tint = np.where(signed > 0, AI_COLOR, REAL_COLOR)
    alpha = np.abs(signed) * MAX_OPACITY
    blended = rgb.astype(np.float32) * (1 - alpha) + tint * alpha

    buffer = io.BytesIO()
    Image.fromarray(blended.round().astype(np.uint8)).save(buffer, format="JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def supporting_cells(grid: np.ndarray, towards_ai: bool) -> np.ndarray:
    """Boolean mask of the cells supporting the result the most (at most 20 % of the map)."""
    support = grid if towards_ai else -grid
    count = max(1, round(grid.size * MASKED_SHARE))
    threshold = np.sort(support, axis=None)[-count]
    return (support >= threshold) & (support > 0)


def build_check(before: float, after: float, cells: np.ndarray, towards_ai: bool) -> dict[str, Any]:
    """Result of the counter-test: the model is run again without the regions it relied on."""
    return {
        "score_before": round(before, 4),
        "score_after": round(after, 4),
        "masked_share": round(float(cells.mean()), 3),
        "towards": "ai" if towards_ai else "real",
    }
