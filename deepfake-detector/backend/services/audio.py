"""Audio deepfake inference using the trained ResNet-18 Log-Mel checkpoint.

Matches the exact preprocessing and architecture from
``audio/01_exploration_audio_deepfake.py``:
- Mono waveform resampled to 16 kHz
- 4-second windows (64 000 samples)
- Log-Mel spectrogram (n_fft=1024, hop_length=512, n_mels=128, HTK mel scale,
  unnormalized filterbank, power -> dB with 10 * log10(clamp(x, 1e-10)))
- Per-window z-score normalization: (x - mean) / (std + 1e-6)
- ResNet-18 adapted to 1 input channel and binary logit output (Real=0, Fake=1)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import threading
from typing import Any

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torchvision import models

from services.attribution import build_check, overlay, supporting_cells


MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
AUDIO_CHECKPOINT_NAME = "best_audio_model.pth"

TARGET_SR = 16000
DURATION_SEC = 4
MAX_SAMPLES = TARGET_SR * DURATION_SEC  # 64 000 samples
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
SLICES = 8  # parts of a window hidden in turn: 0.5 s each, or 16 mel bands each

INFERENCE_LOCK = threading.Lock()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Confidence band thresholds matching the README contract
REAL_THRESHOLD = 0.4
FAKE_THRESHOLD = 0.6


class AudioDecodeError(Exception):
    """Raised when an uploaded audio file cannot be decoded."""


class AudioModelUnavailableError(Exception):
    """Raised when the audio checkpoint is missing or incompatible."""


class AudioDeepfakeDetector(nn.Module):
    """ResNet-18 binary classifier operating on 1-channel Log-Mel spectrograms."""

    def __init__(self) -> None:
        super().__init__()
        self.resnet = models.resnet18(weights=None)
        self.resnet.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnet(x).squeeze(1)


def audio_checkpoint_path() -> Path | None:
    path = MODEL_DIR / AUDIO_CHECKPOINT_NAME
    return path if path.is_file() else None


@lru_cache(maxsize=1)
def _htk_mel_filterbank() -> torch.Tensor:
    """Build the exact HTK Mel filterbank used by torchaudio.transforms.MelSpectrogram.

    torchaudio defaults: f_min=0.0, f_max=sr/2, n_mels=128, mel_scale='htk', norm=None.
    Computing it in pure PyTorch keeps inference identical to the Colab notebook
    without requiring a platform-specific torchaudio binary.
    """
    n_freqs = N_FFT // 2 + 1
    all_freqs = torch.linspace(0.0, TARGET_SR / 2.0, n_freqs)

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * float(np.log10(1.0 + hz / 700.0))

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_min = hz_to_mel(0.0)
    m_max = hz_to_mel(TARGET_SR / 2.0)
    m_pts = torch.linspace(m_min, m_max, N_MELS + 2)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]

    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)  # (n_freqs, n_mels + 2)
    zero = torch.zeros(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = torch.maximum(zero, torch.minimum(down_slopes, up_slopes))  # (n_freqs, n_mels)
    return fb


@lru_cache(maxsize=1)
def _hann_window() -> torch.Tensor:
    return torch.hann_window(N_FFT)


def _waveform_to_log_mel(segment: torch.Tensor) -> torch.Tensor:
    """Convert a 1D 16 kHz waveform of length MAX_SAMPLES to [1, 128, 126] Log-Mel."""
    stft = torch.stft(
        segment,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=N_FFT,
        window=_hann_window(),
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    power_spec = stft.abs().pow(2.0)  # (n_freqs, time)
    mel_spec = torch.matmul(_htk_mel_filterbank().T, power_spec)  # (n_mels, time)
    # Matches torchaudio.transforms.AmplitudeToDB(stype='power', top_db=None)
    log_spec = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
    log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)
    return log_spec.unsqueeze(0)


@lru_cache(maxsize=1)
def load_audio_model() -> AudioDeepfakeDetector:
    path = audio_checkpoint_path()
    if path is None:
        raise AudioModelUnavailableError(f"Checkpoint audio manquant : {AUDIO_CHECKPOINT_NAME}")

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise AudioModelUnavailableError(f"Impossible de charger le checkpoint {path.name}.") from exc

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict):
        raise AudioModelUnavailableError(f"Le checkpoint {path.name} ne contient pas de state_dict valide.")

    model = AudioDeepfakeDetector()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise AudioModelUnavailableError(
            "Le checkpoint audio ne correspond pas à l'architecture AudioDeepfakeDetector (ResNet-18 1 canal)."
        ) from exc

    model.to(DEVICE).eval()
    return model


def load_waveform(audio_path: str | Path) -> tuple[torch.Tensor, float]:
    """Load an audio file as a 1D float32 tensor at 16 kHz mono and return (waveform, duration_s)."""
    path_str = str(audio_path)
    waveform_np: np.ndarray | None = None
    sample_rate: int | None = None

    # 1. Try soundfile first (fast, native support for WAV, FLAC, OGG, OPUS, MP3)
    try:
        data, sr = sf.read(path_str, dtype="float32", always_2d=False)
        waveform_np = np.asarray(data, dtype=np.float32)
        if waveform_np.ndim > 1:
            waveform_np = waveform_np.mean(axis=1)
        sample_rate = int(sr)
    except Exception:
        waveform_np = None

    # 2. Fallback to librosa (handles additional formats when audioread/ffmpeg is available)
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
    """Slice a 16 kHz waveform into 4-second windows (padded if shorter than 4s)."""
    total_samples = waveform.shape[0]
    if total_samples <= MAX_SAMPLES:
        padded = torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - total_samples))
        return [(0.0, round(total_samples / TARGET_SR, 2), padded)]

    windows: list[tuple[float, float, torch.Tensor]] = []
    for start in range(0, total_samples, MAX_SAMPLES):
        end = min(start + MAX_SAMPLES, total_samples)
        chunk = waveform[start:end]
        # Skip tiny trailing remnants (< 0.5s) unless it is the only chunk
        if chunk.shape[0] < TARGET_SR // 2 and windows:
            break
        if chunk.shape[0] < MAX_SAMPLES:
            chunk = torch.nn.functional.pad(chunk, (0, MAX_SAMPLES - chunk.shape[0]))
        windows.append((round(start / TARGET_SR, 2), round(end / TARGET_SR, 2), chunk))
    return windows


def _score_to_label(score: float) -> str:
    if score >= FAKE_THRESHOLD:
        return "probablement généré"
    if score <= REAL_THRESHOLD:
        return "probablement réel"
    return "incertain"


def _build_explanation(score: float, segments: list[dict[str, float]]) -> str:
    suspects = [s for s in segments if s["score"] >= FAKE_THRESHOLD]
    if score >= FAKE_THRESHOLD:
        if suspects:
            peak = max(suspects, key=lambda s: s["score"])
            return (
                f"{len(suspects)} fenêtre(s) sur {len(segments)} dépassent le seuil IA, "
                f"avec un maximum de {peak['score'] * 100:.1f}% entre {peak['t_debut']:.1f}s et {peak['t_fin']:.1f}s."
            )
        return "La moyenne des fenêtres analysées dépasse le seuil IA."
    if score <= REAL_THRESHOLD:
        return f"{len(suspects)} fenêtre(s) sur {len(segments)} dépassent le seuil IA ; la moyenne reste sous le seuil réel."
    return "La moyenne des fenêtres se situe entre les deux seuils : vérification humaine conseillée."


def _band_edges_hz(bands: int) -> list[float]:
    """Frequency limits (Hz) of ``bands`` equal slices of the HTK mel axis."""
    top_mel = 2595.0 * np.log10(1.0 + (TARGET_SR / 2.0) / 700.0)
    return [float(700.0 * (10.0 ** (top_mel * i / bands / 2595.0) - 1.0)) for i in range(bands + 1)]


def _window_logits(model: AudioDeepfakeDetector, specs: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(specs.to(DEVICE)).reshape(-1).cpu()


def _slice_influence(model: AudioDeepfakeDetector, spec: torch.Tensor, logit: float, axis: int) -> np.ndarray:
    """Drop of the logit when each of the ``SLICES`` parts of ``axis`` is hidden.

    A hidden part is set to 0, the mean level of a normalized spectrogram.
    """
    hidden = []
    for part in torch.arange(spec.shape[axis]).tensor_split(SLICES):
        copy = spec.clone()
        copy.index_fill_(axis, part, 0.0)
        hidden.append(copy)
    return logit - _window_logits(model, torch.stack(hidden)).numpy()


def _explain_window(
    model: AudioDeepfakeDetector, spec: torch.Tensor, logit: float, window: dict[str, float], towards_ai: bool
) -> dict[str, Any]:
    """Influence of every half second and of every frequency band of one 4 s window.

    Occlusion of whole slices is used rather than Grad-CAM: on real recordings, the regions
    designated by Grad-CAM weighed no more than random ones, whereas these slices do.
    """
    by_time = _slice_influence(model, spec, logit, axis=2)
    by_band = _slice_influence(model, spec, logit, axis=1)

    start = window["t_debut"]
    step = DURATION_SEC / SLICES
    # Windows shorter than 4 s are completed with silence, which the model also reads.
    padding = [start + i * step >= window["t_fin"] for i in range(SLICES)]

    cells = supporting_cells(by_time, towards_ai)
    masked = spec.clone()
    for hide, part in zip(cells, torch.arange(spec.shape[2]).tensor_split(SLICES)):
        if hide:
            masked.index_fill_(2, part, 0.0)
    score_after = float(torch.sigmoid(_window_logits(model, masked.unsqueeze(0)))[0])

    levels = spec[0].numpy()
    low, high = np.percentile(levels, (2, 99.5))
    gray = (np.clip((levels - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)
    # Low frequencies at the bottom, as in a usual spectrogram.
    picture = cv2.resize(np.flipud(gray), (480, 240), interpolation=cv2.INTER_LINEAR)
    picture = np.repeat(picture[..., None], 3, axis=2)

    edges = _band_edges_hz(SLICES)
    return {
        "method": "occlusion",
        "unit": "log-odds",
        "window": window,
        "heatmaps": [
            {"image": overlay(picture, by_time[None, :], float(np.abs(by_time).max())), "width": 480, "height": 240}
        ],
        "times": [
            {
                "t_debut": round(start + i * step, 2),
                "t_fin": round(start + (i + 1) * step, 2),
                "contribution": round(float(value), 4),
                "padding": padding[i],
            }
            for i, value in enumerate(by_time)
        ],
        "bands": [
            {"hz_min": round(edges[i]), "hz_max": round(edges[i + 1]), "contribution": round(float(value), 4)}
            for i, value in enumerate(by_band)
        ],
        "check": build_check(window["score"], score_after, cells, towards_ai),
    }


def predict_audio(audio_path: str | Path) -> dict[str, Any]:
    """Run ResNet-18 Log-Mel inference on an audio file and return the common JSON contract."""
    with INFERENCE_LOCK:
        model = load_audio_model()

    waveform, duration_seconds = load_waveform(audio_path)
    windows = _slice_windows(waveform)
    specs = torch.stack([_waveform_to_log_mel(chunk) for _, _, chunk in windows])

    with INFERENCE_LOCK:
        logits = _window_logits(model, specs)
    probs = torch.sigmoid(logits).tolist()

    all_segments = [
        {"t_debut": t_start, "t_fin": t_end, "score": round(float(prob), 4)}
        for (t_start, t_end, _), prob in zip(windows, probs)
    ]
    fake_probability = float(sum(probs) / len(probs))
    towards_ai = fake_probability >= 0.5
    # The window weighing most in favour of the result.
    key = probs.index(max(probs) if towards_ai else min(probs))
    with INFERENCE_LOCK:
        explanation = _explain_window(model, specs[key], float(logits[key]), all_segments[key], towards_ai)
    suspect_segments = [seg for seg in all_segments if seg["score"] >= 0.5]

    return {
        "media_type": "audio",
        "score": round(fake_probability, 4),
        "label": _score_to_label(fake_probability),
        "segments_suspects": suspect_segments,
        "segments": all_segments,
        "explication": _build_explanation(fake_probability, all_segments),
        "explanation": explanation,
        "duration_seconds": round(duration_seconds, 2),
        "models": {"ResNet18-Audio": round(fake_probability, 4)},
        "device": str(DEVICE),
    }
