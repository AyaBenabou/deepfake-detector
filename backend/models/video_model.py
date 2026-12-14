"""Modèle VIDÉO : ensemble EfficientNet-B0 + ResNet50 sur 16 frames OpenCV.

Prérequis :
  - backend/weights/efficientnet_b0_best.pt
  - backend/weights/resnet50_best.pt (ou resnet50-best.pt)
  - architectures torchvision binaires (1 logit par frame, sigmoid -> P(fake))
  - prétraitement : Resize(256) + CenterCrop(224) + ToTensor + Normalize(ImageNet)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tempfile
import threading
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image
from torch import nn
from torchvision import models, transforms

from .fusion import build_response, verdict_from_score


BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_DIRS = (BACKEND_DIR / "weights", BACKEND_DIR / "models")
CHECKPOINT_CANDIDATES = {
    "EfficientNet-B0": ("efficientnet_b0_best.pt",),
    "ResNet50": ("resnet50_best.pt", "resnet50-best.pt"),
}
IMAGE_SIZE = 224
MAX_SAMPLED_FRAMES = 16
INFERENCE_LOCK = threading.Lock()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREPROCESS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


class VideoDecodeError(Exception):
    """Raised when OpenCV cannot decode usable frames from an uploaded video."""


class ModelUnavailableError(Exception):
    """Raised when a checkpoint cannot be loaded with its expected architecture."""


def checkpoint_paths() -> dict[str, Path | None]:
    paths: dict[str, Path | None] = {}
    for name, candidates in CHECKPOINT_CANDIDATES.items():
        found = None
        for directory in MODEL_DIRS:
            found = next(
                (directory / candidate for candidate in candidates if (directory / candidate).is_file()),
                None,
            )
            if found is not None:
                break
        paths[name] = found
    return paths


def is_ready() -> bool:
    return all(path is not None for path in checkpoint_paths().values())


def model_status() -> list[dict[str, Any]]:
    paths = checkpoint_paths()
    return [
        {
            "name": name,
            "available": paths[name] is not None,
            "file": paths[name].name if paths[name] else CHECKPOINT_CANDIDATES[name][0],
        }
        for name in CHECKPOINT_CANDIDATES
    ]


def _read_state_dict(path: Path) -> dict[str, Any]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelUnavailableError(f"Le checkpoint {path.name} ne peut pas être chargé.") from exc

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict):
        raise ModelUnavailableError(f"Le checkpoint {path.name} ne contient pas de state_dict.")

    keys = list(state)
    if keys and all(key.startswith("module.") for key in keys):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state


@lru_cache(maxsize=1)
def load_models() -> dict[str, nn.Module]:
    paths = checkpoint_paths()
    missing = [name for name, path in paths.items() if path is None]
    if missing:
        raise ModelUnavailableError(
            "Checkpoint(s) vidéo manquant(s) : "
            + ", ".join(missing)
            + ". Place efficientnet_b0_best.pt et resnet50_best.pt dans backend/weights/."
        )

    efficientnet = models.efficientnet_b0(weights=None)
    efficientnet.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True), nn.Linear(1280, 1))

    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(2048, 1))

    networks = {"EfficientNet-B0": efficientnet, "ResNet50": resnet}
    try:
        for name, model in networks.items():
            path = paths[name]
            assert path is not None
            model.load_state_dict(_read_state_dict(path), strict=True)
            model.to(DEVICE).eval()
    except (RuntimeError, ModelUnavailableError) as exc:
        raise ModelUnavailableError(
            "Un checkpoint ne correspond pas à l'architecture binaire attendue "
            "(torchvision EfficientNet-B0/ResNet50, une sortie logit)."
        ) from exc
    return networks


def extract_video_frames(video_path: str | Path) -> tuple[torch.Tensor, float, list[float]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoDecodeError("Le fichier n'a pas pu être ouvert comme vidéo.")

    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        valid_fps = fps if np.isfinite(fps) and fps > 0 else 0.0
        duration_seconds = frame_count / valid_fps if frame_count > 0 and valid_fps > 0 else 0.0

        tensors: list[torch.Tensor] = []
        timestamps: list[float] = []

        if frame_count > 0:
            positions = np.unique(
                np.linspace(0, frame_count - 1, num=min(frame_count, MAX_SAMPLED_FRAMES), dtype=np.int64)
            )
            for position in positions:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
                ok, frame = capture.read()
                if not ok or frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensors.append(PREPROCESS(Image.fromarray(rgb)))
                timestamps.append(float(position / valid_fps) if valid_fps > 0 else float(len(timestamps)))
        else:
            # Fallback séquentiel pour certains conteneurs (ex. WebM) sans métadonnées FRAME_COUNT
            frames_read: list[tuple[np.ndarray, float]] = []
            idx = 0
            while len(frames_read) < MAX_SAMPLED_FRAMES * 8:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                pos_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                t_sec = pos_ms / 1000.0 if np.isfinite(pos_ms) and pos_ms >= 0 else (idx / valid_fps if valid_fps > 0 else float(idx))
                frames_read.append((frame, t_sec))
                idx += 1
            if frames_read:
                pick = np.unique(
                    np.linspace(0, len(frames_read) - 1, num=min(len(frames_read), MAX_SAMPLED_FRAMES), dtype=np.int64)
                )
                for p in pick:
                    frame, t_sec = frames_read[int(p)]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    tensors.append(PREPROCESS(Image.fromarray(rgb)))
                    timestamps.append(t_sec)
                duration_seconds = max(duration_seconds, frames_read[-1][1])

        if not tensors:
            raise VideoDecodeError("Aucune image n'a pu être extraite de cette vidéo.")
        return torch.stack(tensors), duration_seconds, timestamps
    finally:
        capture.release()


def _positive_probabilities(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    probabilities = []
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size].to(DEVICE)
            logits = model(batch)
            if logits.ndim == 1:
                logits = logits.unsqueeze(1)
            if logits.ndim != 2 or logits.shape[1] != 1:
                raise ModelUnavailableError("Les modèles doivent produire un seul logit par image.")
            probabilities.append(torch.sigmoid(logits[:, 0]).cpu())
    return torch.cat(probabilities)


def _extract_suspect_segments(
    timestamps: list[float],
    frame_scores: list[float],
    duration_seconds: float,
    threshold: float = 0.5,
) -> list[dict[str, float]]:
    if not timestamps or not frame_scores:
        return []

    n = len(timestamps)
    if duration_seconds > 0 and n > 1:
        half_step = duration_seconds / (2.0 * n)
    elif duration_seconds > 0:
        half_step = duration_seconds / 2.0
    else:
        half_step = 0.5

    raw_segments: list[tuple[float, float, list[float]]] = []
    for t, score in zip(timestamps, frame_scores):
        if score < threshold:
            continue
        start = max(0.0, t - half_step)
        end = min(duration_seconds, t + half_step) if duration_seconds > 0 else t + half_step
        if raw_segments and start <= raw_segments[-1][1] + 0.05:
            prev_start, _, prev_scores = raw_segments[-1]
            raw_segments[-1] = (prev_start, max(raw_segments[-1][1], end), prev_scores + [score])
        else:
            raw_segments.append((start, end, [score]))

    return [
        {
            "debut": round(start, 2),
            "fin": round(end, 2),
            "score": round(float(sum(scores) / len(scores)), 4),
        }
        for start, end, scores in raw_segments
    ]


def _fiabilite_video(sampled_frames: int, model_scores: dict[str, float]) -> str:
    values = list(model_scores.values())
    spread = max(values) - min(values) if len(values) >= 2 else 0.0
    if sampled_frames >= 8 and spread <= 0.25:
        return "elevee"
    if sampled_frames >= 4:
        return "moyenne"
    return "faible"


def _build_explanation(score: float, sampled_frames: int, model_scores: dict[str, float]) -> str:
    verdict = verdict_from_score(score)
    pct = round(score * 100)
    details = ", ".join(f"{name} : {round(val * 100)} %" for name, val in model_scores.items())
    if verdict == "genere":
        base = (
            f"Des artefacts visuels caractéristiques d'une génération par IA ont été détectés "
            f"({pct} % sur {sampled_frames} images analysées ; {details})."
        )
    elif verdict == "reel":
        base = (
            f"Aucune anomalie visuelle significative détectée "
            f"({pct} % sur {sampled_frames} images échantillonnées ; {details})."
        )
    else:
        base = (
            f"Résultat intermédiaire entre les modèles visuels "
            f"({pct} % sur {sampled_frames} images ; {details}) ; vérification humaine conseillée."
        )
    return base + " Estimation probabiliste, pas une preuve absolue."


def predict_video(video_path: str | Path, filename: str | None = None) -> dict[str, Any]:
    with INFERENCE_LOCK:
        models_by_name = load_models()

    images, duration_seconds, timestamps = extract_video_frames(video_path)
    with INFERENCE_LOCK:
        per_model_probs = {
            name: _positive_probabilities(model, images)
            for name, model in models_by_name.items()
        }

    model_scores = {
        name: float(probs.mean().item())
        for name, probs in per_model_probs.items()
    }
    ensemble_per_frame = torch.stack(list(per_model_probs.values()), dim=0).mean(dim=0).tolist()
    fake_probability = sum(model_scores.values()) / len(model_scores)
    fiabilite = _fiabilite_video(len(images), model_scores)
    suspect_segments = _extract_suspect_segments(timestamps, ensemble_per_frame, duration_seconds)

    return build_response(
        modalite="video",
        score=fake_probability,
        fiabilite=fiabilite,
        heatmap=None,
        segments=suspect_segments,
        explication=_build_explanation(fake_probability, len(images), model_scores),
        stub=False,
        duration_seconds=duration_seconds,
        sampled_frames=len(images),
        models=model_scores,
        device=str(DEVICE),
        filename=filename,
    )


def analyze(data: bytes, filename: str | None = None) -> dict[str, Any]:
    suffix = Path(filename or "upload.mp4").suffix.lower() or ".mp4"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="df-video-", suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            temp_path = Path(tmp.name)
        return predict_video(temp_path, filename=filename)
    except VideoDecodeError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
