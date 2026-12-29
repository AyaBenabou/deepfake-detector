"""Audio deepfake inference (v2) using fine-tuned facebook/wav2vec2-xls-r-300m.

Matches ``audio/02_Train_XLSR_Audio_Deepfake.ipynb`` and returns the full
explainability contract expected by ``mobile/src/components/ResultView.js``:
- Mono 16 kHz waveform sliced into 4-second windows (max 6 evenly spaced windows)
- Per-window z-score normalization: (w - mean) / (std + 1e-6)
- Wav2Vec2 XLS-R 300M (128 languages including French) + mean/std pooling + binary head
- Logit recentering on the checkpoint's EER threshold so optimal decision maps to 0.50
- Genuine waveform occlusion on the decisive 4s window:
  * 8 half-second time slices (0.5 s each, zeroed in time domain)
  * 4 acoustic frequency bands (0-8 kHz HTK-Mel spaced, notched via rFFT/irFFT)
  * Faithfulness counter-test (masking supporting time slices -> score_after)
  * Base64 JPEG spectrogram background with temporal contribution overlay
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import threading
from typing import Any

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch
from torch import nn

from services.attribution import build_check, overlay, supporting_cells


BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_DIRS = (BACKEND_DIR / "weights", BACKEND_DIR / "models")
AUDIO_CHECKPOINT_NAME = "best_audio_xlsr.pt"
AUDIO_MODEL_NAME = "XLS-R-300M-Audio"
DEFAULT_BACKBONE_NAME = "facebook/wav2vec2-xls-r-300m"

TARGET_SR = 16000
DURATION_SEC = 4
MAX_SAMPLES = TARGET_SR * DURATION_SEC  # 64 000 samples
MAX_SAMPLED_WINDOWS = 6                 # Caps CPU latency on long recordings
INFERENCE_BATCH_SIZE = 2

# Explainability parameters
SLICES = 8      # 0.5 s time slices in the decisive 4 s window
FREQ_BANDS = 4  # 4 acoustic bands across 0-8 kHz (HTK Mel scale)

# Visualization spectrogram parameters (display background only)
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128

INFERENCE_LOCK = threading.Lock()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REAL_THRESHOLD = 0.4
FAKE_THRESHOLD = 0.6


class AudioDecodeError(Exception):
    """Raised when an uploaded audio file cannot be decoded."""


class AudioModelUnavailableError(Exception):
    """Raised when the XLS-R checkpoint or transformers dependency is unavailable."""


class XLSRDeepfakeDetector(nn.Module):
    """Multilingual Wav2Vec2 XLS-R 300M encoder + mean/std pooling + binary head."""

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

        hidden_size = config.hidden_size  # 1024 for XLS-R 300M
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(waveforms).last_hidden_state
        mean_pool = hidden.mean(dim=1)
        std_pool = hidden.std(dim=1).clamp(min=1e-6)
        pooled = torch.cat([mean_pool, std_pool], dim=1)
        return self.head(pooled).squeeze(1)


def audio_checkpoint_path() -> Path | None:
    for directory in MODEL_DIRS:
        candidate = directory / AUDIO_CHECKPOINT_NAME
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def _htk_mel_filterbank() -> torch.Tensor:
    n_freqs = N_FFT // 2 + 1
    all_freqs = torch.linspace(0.0, TARGET_SR / 2.0, n_freqs)
    m_min = 0.0
    m_max = 2595.0 * float(np.log10(1.0 + (TARGET_SR / 2.0) / 700.0))
    m_pts = torch.linspace(m_min, m_max, N_MELS + 2)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    zero = torch.zeros(1)
    return torch.maximum(zero, torch.minimum((-slopes[:, :-2]) / f_diff[:-1], slopes[:, 2:] / f_diff[1:]))


@lru_cache(maxsize=1)
def _hann_window() -> torch.Tensor:
    return torch.hann_window(N_FFT)


def _waveform_to_log_mel(segment: torch.Tensor) -> torch.Tensor:
    """Compute a 1x128x126 Log-Mel spectrogram image for visual explanation rendering."""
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
    power_spec = stft.abs().pow(2.0)
    mel_spec = torch.matmul(_htk_mel_filterbank().T, power_spec)
    log_spec = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
    log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)
    return log_spec.unsqueeze(0)


@lru_cache(maxsize=1)
def load_audio_model() -> tuple[XLSRDeepfakeDetector, float]:
    """Load the XLS-R v2 checkpoint and return (model, calibrated_threshold)."""
    path = audio_checkpoint_path()
    if path is None:
        raise AudioModelUnavailableError(
            f"Checkpoint audio v2 manquant : {AUDIO_CHECKPOINT_NAME} "
            f"(à placer dans backend/weights/ ou backend/models/)."
        )

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise AudioModelUnavailableError(f"Impossible de charger le checkpoint {path.name}.") from exc

    if not isinstance(ckpt, dict) or "trainable_state_dict" not in ckpt:
        raise AudioModelUnavailableError(f"Format de checkpoint invalide dans {path.name}.")

    backbone_name = str(ckpt.get("backbone_name", DEFAULT_BACKBONE_NAME))
    threshold = float(ckpt.get("recommended_threshold", 0.5))
    threshold = min(1.0 - 1e-4, max(1e-4, threshold))

    model = XLSRDeepfakeDetector(backbone_name=backbone_name)
    try:
        model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
    except RuntimeError as exc:
        raise AudioModelUnavailableError(
            f"Les poids de {path.name} ne correspondent pas à XLSRDeepfakeDetector."
        ) from exc

    model.to(DEVICE).eval()
    return model, threshold


def load_waveform(audio_path: str | Path) -> tuple[torch.Tensor, float]:
    """Load an audio file as a 1D float32 tensor at 16 kHz mono and return (waveform, duration_s)."""
    path_str = str(audio_path)
    waveform_np: np.ndarray | None = None
    sample_rate: int | None = None

    try:
        data, sr = sf.read(path_str, dtype="float32", always_2d=False)
        waveform_np = np.asarray(data, dtype=np.float32)
        if waveform_np.ndim > 1:
            waveform_np = waveform_np.mean(axis=1)
        sample_rate = int(sr)
    except Exception:
        waveform_np = None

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
    """Slice a 16 kHz waveform into 4-second windows (max MAX_SAMPLED_WINDOWS evenly spaced)."""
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

    if len(windows) > MAX_SAMPLED_WINDOWS:
        idxs = np.unique(np.linspace(0, len(windows) - 1, num=MAX_SAMPLED_WINDOWS, dtype=np.int64))
        windows = [windows[int(i)] for i in idxs]
    return windows


def _normalize_window(chunk: torch.Tensor) -> torch.Tensor:
    return (chunk - chunk.mean()) / (chunk.std() + 1e-6)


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
                f"{len(suspects)} fenêtre(s) sur {len(segments)} dépassent le seuil IA (XLS-R 300M), "
                f"avec un maximum de {peak['score'] * 100:.1f}% entre {peak['t_debut']:.1f}s et {peak['t_fin']:.1f}s."
            )
        return "La moyenne des fenêtres analysées par XLS-R 300M dépasse le seuil IA."
    if score <= REAL_THRESHOLD:
        return (
            f"{len(suspects)} fenêtre(s) sur {len(segments)} dépassent le seuil IA ; "
            f"la moyenne XLS-R 300M reste sous le seuil réel."
        )
    return "La moyenne des fenêtres se situe entre les deux seuils : vérification humaine conseillée."


def _band_edges_hz(bands: int) -> list[float]:
    """Frequency limits (Hz) of ``bands`` equal slices along the HTK mel axis."""
    top_mel = 2595.0 * np.log10(1.0 + (TARGET_SR / 2.0) / 700.0)
    return [float(700.0 * (10.0 ** (top_mel * i / bands / 2595.0) - 1.0)) for i in range(bands + 1)]


def _window_logits(model: nn.Module, waveforms: torch.Tensor, logit_offset: float = 0.0) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(waveforms), INFERENCE_BATCH_SIZE):
            batch = waveforms[start : start + INFERENCE_BATCH_SIZE].to(DEVICE)
            logits = model(batch).reshape(-1).cpu() - logit_offset
            outputs.append(logits)
    return torch.cat(outputs)


def _time_occlusion(model: nn.Module, wav: torch.Tensor, logit: float, logit_offset: float) -> np.ndarray:
    """Measure log-odds drop when each of the SLICES half-second time chunks is muted."""
    hidden = []
    for part in torch.arange(wav.shape[0]).tensor_split(SLICES):
        copy = wav.clone()
        copy[part] = 0.0
        hidden.append(copy)
    return logit - _window_logits(model, torch.stack(hidden), logit_offset).numpy()


def _band_occlusion(model: nn.Module, wav: torch.Tensor, logit: float, logit_offset: float) -> tuple[list[float], np.ndarray]:
    """Measure log-odds drop when each HTK-Mel frequency band is notched out via rFFT/irFFT."""
    edges = _band_edges_hz(FREQ_BANDS)
    spec = torch.fft.rfft(wav)
    freqs = torch.fft.rfftfreq(wav.shape[0], d=1.0 / TARGET_SR)

    hidden = []
    for i in range(FREQ_BANDS):
        masked_spec = spec.clone()
        band_mask = (freqs >= edges[i]) & (freqs <= edges[i + 1])
        masked_spec[band_mask] = 0
        rebuilt = torch.fft.irfft(masked_spec, n=wav.shape[0])
        hidden.append(rebuilt)
    return edges, logit - _window_logits(model, torch.stack(hidden), logit_offset).numpy()


def _explain_window(
    model: nn.Module,
    wav: torch.Tensor,
    logit: float,
    logit_offset: float,
    window: dict[str, float],
    towards_ai: bool,
) -> dict[str, Any]:
    """Explain the decisive 4 s window via genuine time and frequency-band waveform occlusion."""
    by_time = _time_occlusion(model, wav, logit, logit_offset)
    edges, by_band = _band_occlusion(model, wav, logit, logit_offset)

    start = window["t_debut"]
    step = DURATION_SEC / SLICES
    padding = [start + i * step >= window["t_fin"] for i in range(SLICES)]

    cells = supporting_cells(by_time, towards_ai)
    masked = wav.clone()
    for hide, part in zip(cells, torch.arange(wav.shape[0]).tensor_split(SLICES)):
        if hide:
            masked[part] = 0.0
    score_after = float(torch.sigmoid(_window_logits(model, masked.unsqueeze(0), logit_offset))[0])

    # Spectrogram visualization background (graves at bottom, aigus at top)
    levels = _waveform_to_log_mel(wav)[0].numpy()
    low, high = np.percentile(levels, (2, 99.5))
    gray = (np.clip((levels - low) / max(high - low, 1e-6), 0.0, 1.0) * 255).astype(np.uint8)
    picture = cv2.resize(np.flipud(gray), (480, 240), interpolation=cv2.INTER_CUBIC)
    picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB)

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
    """Run XLS-R 300M inference on an audio file and return the common JSON contract."""
    with INFERENCE_LOCK:
        model, decision_threshold = load_audio_model()

    waveform, duration_seconds = load_waveform(audio_path)
    windows = _slice_windows(waveform)
    norm_chunks = torch.stack([_normalize_window(chunk) for _, _, chunk in windows])
    logit_offset = math.log(decision_threshold / (1.0 - decision_threshold))

    with INFERENCE_LOCK:
        logits = _window_logits(model, norm_chunks, logit_offset)
    probs = torch.sigmoid(logits).tolist()

    all_segments = [
        {"t_debut": t_start, "t_fin": t_end, "score": round(float(prob), 4)}
        for (t_start, t_end, _), prob in zip(windows, probs)
    ]
    fake_probability = float(sum(probs) / len(probs))
    towards_ai = fake_probability >= 0.5
    key = probs.index(max(probs) if towards_ai else min(probs))

    with INFERENCE_LOCK:
        explanation = _explain_window(model, norm_chunks[key], float(logits[key]), logit_offset, all_segments[key], towards_ai)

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
        "models": {AUDIO_MODEL_NAME: round(fake_probability, 4)},
        "device": str(DEVICE),
    }
