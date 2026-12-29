"""Modèle AUDIO (v2) : facebook/wav2vec2-xls-r-300m fine-tuné sur forme d'onde 16 kHz.

Correspond exactement au prétraitement et à l'architecture entraînée dans
``audio/02_Train_XLSR_Audio_Deepfake.ipynb`` :
  - Signal audio mono rééchantillonné à 16 kHz
  - Découpage en fenêtres de 4 secondes (64 000 échantillons, zero-padding si < 4 s)
  - Normalisation par fenêtre : (waveform - mean) / (std + 1e-6)
  - Encodeur multilingue ``facebook/wav2vec2-xls-r-300m`` (128 langues dont le français)
    + pooling statistique (moyenne + écart-type, 2048 dim) + tête de classification binaire
  - Recentrage des logits sur ``recommended_threshold`` (seuil EER) pour aligner la
    probabilité calibrée sur les 3 bandes SynthScan (0,35 / 0,65).
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import tempfile
import threading
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException
from torch import nn

from .fusion import SEUIL_GENERE, build_response, verdict_from_score


BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_DIRS = (BACKEND_DIR / "weights", BACKEND_DIR / "models")
AUDIO_CHECKPOINT_NAME = "best_audio_xlsr.pt"
DEFAULT_BACKBONE_NAME = "facebook/wav2vec2-xls-r-300m"

TARGET_SR = 16000
DURATION_SEC = 4
MAX_SAMPLES = TARGET_SR * DURATION_SEC  # 64 000 échantillons
MAX_SAMPLED_WINDOWS = 6                 # Évite de saturer le CPU/RAM sur les audios longs
INFERENCE_BATCH_SIZE = 2

INFERENCE_LOCK = threading.Lock()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AudioDecodeError(Exception):
    """Raised when an uploaded audio file cannot be decoded."""


class AudioModelUnavailableError(Exception):
    """Raised when the XLS-R audio checkpoint or transformers dependency is unavailable."""


class XLSRDeepfakeDetector(nn.Module):
    """Encodeur multilingue Wav2Vec2 XLS-R 300M + pooling (mean/std) + tête binaire."""

    def __init__(self, backbone_name: str = DEFAULT_BACKBONE_NAME) -> None:
        super().__init__()
        try:
            from transformers import AutoConfig, AutoModel
        except ImportError as exc:
            raise AudioModelUnavailableError(
                "Le paquet 'transformers' est requis pour charger le modèle audio XLS-R "
                "(pip install transformers)."
            ) from exc

        config = AutoConfig.from_pretrained(backbone_name)
        config.mask_time_prob = 0.0
        self.backbone = AutoModel.from_pretrained(backbone_name, config=config)

        hidden_size = config.hidden_size  # 1024 pour XLS-R 300M
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(waveforms).last_hidden_state  # [B, T, 1024]
        mean_pool = hidden.mean(dim=1)
        std_pool = hidden.std(dim=1).clamp(min=1e-6)
        pooled = torch.cat([mean_pool, std_pool], dim=1)    # [B, 2048]
        return self.head(pooled).squeeze(1)


def audio_checkpoint_path() -> Path | None:
    for directory in MODEL_DIRS:
        candidate = directory / AUDIO_CHECKPOINT_NAME
        if candidate.is_file():
            return candidate
    return None


def is_ready() -> bool:
    return audio_checkpoint_path() is not None


def model_status() -> list[dict[str, Any]]:
    path = audio_checkpoint_path()
    return [
        {
            "name": "XLS-R-300M-Audio",
            "available": path is not None,
            "file": path.name if path else AUDIO_CHECKPOINT_NAME,
        }
    ]


@lru_cache(maxsize=1)
def load_audio_model() -> tuple[XLSRDeepfakeDetector, float]:
    """Charge le checkpoint XLS-R v2 et retourne (model, recommended_threshold)."""
    path = audio_checkpoint_path()
    if path is None:
        raise AudioModelUnavailableError(
            f"Checkpoint audio v2 manquant : {AUDIO_CHECKPOINT_NAME}. "
            f"Placez {AUDIO_CHECKPOINT_NAME} dans backend/weights/."
        )

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise AudioModelUnavailableError(f"Impossible de charger le checkpoint {path.name}.") from exc

    if not isinstance(ckpt, dict) or "trainable_state_dict" not in ckpt:
        raise AudioModelUnavailableError(
            f"Format de checkpoint invalide dans {path.name} (clé 'trainable_state_dict' attendue)."
        )

    backbone_name = str(ckpt.get("backbone_name", DEFAULT_BACKBONE_NAME))
    threshold = float(ckpt.get("recommended_threshold", 0.5))
    threshold = min(1.0 - 1e-4, max(1e-4, threshold))

    model = XLSRDeepfakeDetector(backbone_name=backbone_name)
    try:
        model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
    except RuntimeError as exc:
        raise AudioModelUnavailableError(
            f"Les poids de {path.name} ne correspondent pas à l'architecture XLSRDeepfakeDetector."
        ) from exc

    model.to(DEVICE).eval()
    return model, threshold


def load_waveform(audio_path: str | Path) -> tuple[torch.Tensor, float]:
    """Charge un fichier audio en tenseur float32 mono 16 kHz et renvoie (waveform, duration_s)."""
    path_str = str(audio_path)
    waveform_np: np.ndarray | None = None
    sample_rate: int | None = None

    # 1. soundfile en priorité (rapide, natif WAV / FLAC / OGG / OPUS / MP3)
    try:
        data, sr = sf.read(path_str, dtype="float32", always_2d=False)
        waveform_np = np.asarray(data, dtype=np.float32)
        if waveform_np.ndim > 1:
            waveform_np = waveform_np.mean(axis=1)
        sample_rate = int(sr)
    except Exception:
        waveform_np = None

    # 2. Repli librosa (gère M4A/AAC si FFmpeg est installé)
    if waveform_np is None:
        try:
            waveform_np, sr = librosa.load(path_str, sr=TARGET_SR, mono=True)
            waveform_np = np.asarray(waveform_np, dtype=np.float32)
            sample_rate = int(sr)
        except Exception as exc:
            raise AudioDecodeError(
                "Impossible de décoder ce fichier audio. Utilisez un format WAV, MP3, OGG, OPUS ou FLAC "
                "(ou installez FFmpeg sur le serveur pour les fichiers M4A/AAC)."
            ) from exc

    if waveform_np.size == 0 or not sample_rate or sample_rate <= 0:
        raise AudioDecodeError("Le fichier audio est vide ou corrompu.")

    if sample_rate != TARGET_SR:
        waveform_np = librosa.resample(waveform_np, orig_sr=sample_rate, target_sr=TARGET_SR).astype(np.float32)

    duration_seconds = float(len(waveform_np) / TARGET_SR)
    return torch.from_numpy(waveform_np), duration_seconds


def _slice_windows(waveform: torch.Tensor) -> list[tuple[float, float, torch.Tensor]]:
    """Découpe une forme d'onde 16 kHz en fenêtres de 4 s (zero-padding si plus court)."""
    total_samples = waveform.shape[0]
    if total_samples <= MAX_SAMPLES:
        padded = torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - total_samples))
        return [(0.0, round(total_samples / TARGET_SR, 2), padded)]

    windows: list[tuple[float, float, torch.Tensor]] = []
    for start in range(0, total_samples, MAX_SAMPLES):
        end = min(start + MAX_SAMPLES, total_samples)
        chunk = waveform[start:end]
        if chunk.shape[0] < TARGET_SR // 2 and windows:
            break
        if chunk.shape[0] < MAX_SAMPLES:
            chunk = torch.nn.functional.pad(chunk, (0, MAX_SAMPLES - chunk.shape[0]))
        windows.append((round(start / TARGET_SR, 2), round(end / TARGET_SR, 2), chunk))

    # Sur un audio long (> 24 s), échantillonne uniformément MAX_SAMPLED_WINDOWS fenêtres
    if len(windows) > MAX_SAMPLED_WINDOWS:
        idxs = np.unique(np.linspace(0, len(windows) - 1, num=MAX_SAMPLED_WINDOWS, dtype=np.int64))
        windows = [windows[int(i)] for i in idxs]
    return windows


def _fiabilite_audio(duration_seconds: float) -> str:
    if duration_seconds >= 2.0:
        return "elevee"
    if duration_seconds >= 0.8:
        return "moyenne"
    return "faible"


def _build_explanation(score: float, segments: list[dict[str, float]]) -> str:
    verdict = verdict_from_score(score)
    suspects = [s for s in segments if s["score"] >= SEUIL_GENERE]
    if verdict == "genere":
        if suspects:
            peak = max(suspects, key=lambda s: s["score"])
            base = (
                f"Anomalies acoustiques caractéristiques d'une voix synthétique détectées par XLS-R 300M "
                f"(pic à {peak['score'] * 100:.1f} % entre {peak['debut']:.1f}s et {peak['fin']:.1f}s)."
            )
        else:
            base = "Indices de génération vocale par IA détectés par le modèle multilingue XLS-R 300M."
    elif verdict == "reel":
        base = "Aucune anomalie significative détectée par le modèle multilingue XLS-R 300M."
    else:
        base = "Résultat intermédiaire : certains indices acoustiques sont ambigus, vérification humaine conseillée."
    return base + " Estimation probabiliste, pas une preuve absolue."


def predict_audio(audio_path: str | Path, filename: str | None = None) -> dict[str, Any]:
    """Exécute l'inférence XLS-R 300M (v2) sur un fichier audio et renvoie le contrat JSON commun."""
    with INFERENCE_LOCK:
        model, decision_threshold = load_audio_model()

    waveform, duration_seconds = load_waveform(audio_path)
    windows = _slice_windows(waveform)
    inputs = torch.stack(
        [(chunk - chunk.mean()) / (chunk.std() + 1e-6) for _, _, chunk in windows]
    )
    # Recentrage sur le seuil EER afin que threshold -> probabilité calibrée 0.50
    logit_offset = math.log(decision_threshold / (1.0 - decision_threshold))

    with INFERENCE_LOCK:
        probs: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(inputs), INFERENCE_BATCH_SIZE):
                batch = inputs[start : start + INFERENCE_BATCH_SIZE].to(DEVICE)
                logits = model(batch) - logit_offset
                batch_probs = torch.sigmoid(logits).reshape(-1).cpu().tolist()
                probs.extend(batch_probs)

    all_segments = [
        {"debut": t_start, "fin": t_end, "score": round(float(prob), 4)}
        for (t_start, t_end, _), prob in zip(windows, probs)
    ]
    fake_probability = float(sum(probs) / len(probs))
    suspect_segments = [seg for seg in all_segments if seg["score"] >= 0.5]
    fiabilite = _fiabilite_audio(duration_seconds)

    return build_response(
        modalite="audio",
        score=fake_probability,
        fiabilite=fiabilite,
        heatmap=None,
        segments=suspect_segments,
        explication=_build_explanation(fake_probability, all_segments),
        stub=False,
        duration_seconds=duration_seconds,
        models={"XLS-R-300M-Audio": fake_probability},
        device=str(DEVICE),
        filename=filename,
    )


def analyze(data: bytes, filename: str | None = None) -> dict[str, Any]:
    suffix = Path(filename or "upload.wav").suffix.lower() or ".wav"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="df-audio-", suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            temp_path = Path(tmp.name)
        return predict_audio(temp_path, filename=filename)
    except AudioDecodeError as exc:
        raise HTTPException(400, str(exc)) from exc
    except AudioModelUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
