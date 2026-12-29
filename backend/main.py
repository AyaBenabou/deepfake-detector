"""API REST stateless de détection de deepfakes (image / vidéo / audio)."""

from __future__ import annotations

import logging
import socket
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from models import audio_model, image_model, video_model


logger = logging.getLogger(__name__)

app = FastAPI(
    title="SynthScan API",
    description="API d'analyse multimodale (image, vidéo & audio) pour l'application SynthScan.",
    version="1.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("1.1.1.1", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@app.on_event("startup")
def _log_startup_url():
    ip = _detect_lan_ip()
    print(f"[SynthScan API] Backend LAN auto-détecté : http://{ip}:8000 (local : http://localhost:8000)")

MODELS = {
    "image": image_model,
    "video": video_model,
    "audio": audio_model,
}
EXTENSIONS = {
    "image": {"jpg", "jpeg", "png", "webp", "bmp", "heic"},
    "video": {"mp4", "mov", "avi", "mkv", "webm", "3gp"},
    "audio": {"mp3", "wav", "m4a", "opus", "ogg", "amr", "aac", "flac"},
}
MAX_MB = {"image": 20, "video": 500, "audio": 50}


def detect_modality(file: UploadFile) -> str:
    ctype = (file.content_type or "").split("/")[0].lower()
    if ctype in MODELS:
        return ctype
    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    for modality, exts in EXTENSIONS.items():
        if ext in exts:
            return modality
    raise HTTPException(415, "Type de fichier non supporté.")


async def _run_analysis(modality: str, file: UploadFile) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "Fichier vide.")
    limit_bytes = MAX_MB[modality] * 1024 * 1024
    if len(data) > limit_bytes:
        raise HTTPException(413, f"Fichier trop volumineux (max {MAX_MB[modality]} Mo).")

    started_at = time.perf_counter()
    try:
        result = await run_in_threadpool(MODELS[modality].analyze, data, file.filename)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Erreur interne pendant l'analyse %s de %s", modality, file.filename)
        raise HTTPException(500, f"Erreur interne pendant l'analyse {modality}.") from exc

    result["elapsed_seconds"] = round(time.perf_counter() - started_at, 3)
    if file.filename and not result.get("filename"):
        result["filename"] = file.filename
    return result


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": {name: mod.is_ready() for name, mod in MODELS.items()},
        "details": {name: mod.model_status() for name, mod in MODELS.items()},
    }


@app.get("/api/status")
def api_status():
    return {
        "image_ready": image_model.is_ready(),
        "video_ready": video_model.is_ready(),
        "audio_ready": audio_model.is_ready(),
        "models": {name: mod.model_status() for name, mod in MODELS.items()},
    }


@app.post("/analyze")
@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    """Détecte automatiquement la modalité (image / vidéo / audio) et lance l'analyse."""
    modality = detect_modality(file)
    return await _run_analysis(modality, file)


@app.post("/analyze/{modality}")
async def analyze_modality(modality: str, file: UploadFile = File(...)):
    """Force l'analyse sur une modalité précise."""
    if modality not in MODELS:
        raise HTTPException(404, "Modalité inconnue.")
    return await _run_analysis(modality, file)


@app.post("/api/audio/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """Route dédiée à l'analyse audio (Wav2Vec2 XLS-R 300M)."""
    return await _run_analysis("audio", file)


@app.post("/api/video/analyze")
async def analyze_video(file: UploadFile = File(...)):
    """Route dédiée à l'analyse vidéo (EfficientNet-B0 + ResNet50)."""
    return await _run_analysis("video", file)
