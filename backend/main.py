"""API REST stateless de détection de deepfakes (texte / image / vidéo / audio)."""

from __future__ import annotations

import logging
import socket
import time
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from models import audio_model, image_model, text_model, video_model


logger = logging.getLogger(__name__)

app = FastAPI(
    title="SynthScan API",
    description="API d'analyse multimodale (texte, image, vidéo & audio) pour l'application SynthScan.",
    version="1.2.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str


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


async def _run_analysis(modality: str, file: UploadFile) -> dict[str, Any]:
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
    if modality == "video":
        result["max_sampled_frames"] = video_model.MAX_SAMPLED_FRAMES
    return result


@app.get("/health")
def health() -> dict[str, Any]:
    all_models = {
        "text": text_model,
        **MODELS,
    }
    return {
        "status": "ok",
        "models": {name: mod.is_ready() for name, mod in all_models.items()},
        "details": {name: mod.model_status() for name, mod in all_models.items()},
    }


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    limits = text_model.text_limits()
    return {
        "text_ready": bool(limits),
        "image_ready": image_model.is_ready(),
        "video_ready": video_model.is_ready(),
        "audio_ready": audio_model.is_ready(),
        "text_limits": limits,
        "models": {
            "text": text_model.model_status(),
            "image": image_model.model_status(),
            "audio": audio_model.model_status(),
            "video": video_model.model_status(),
        },
    }


@app.post("/api/text/analyze")
def analyze_text(request: TextRequest) -> dict[str, Any]:
    """Analyse un texte (TF-IDF + régression logistique) avec contributions exactes."""
    started_at = time.perf_counter()
    try:
        result = text_model.predict_text(request.text)
    except text_model.TextInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except text_model.TextModelUnavailableError as exc:
        logger.exception("Modèle texte indisponible.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur interne pendant l'analyse du texte")
        raise HTTPException(status_code=500, detail="Erreur interne pendant l'analyse du texte.") from exc
    result["elapsed_seconds"] = round(time.perf_counter() - started_at, 3)
    return result


@app.post("/analyze")
@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    """Détecte automatiquement la modalité (image / vidéo / audio) et lance l'analyse."""
    modality = detect_modality(file)
    return await _run_analysis(modality, file)


@app.post("/analyze/{modality}")
async def analyze_modality(modality: str, file: UploadFile = File(...)) -> dict[str, Any]:
    """Force l'analyse sur une modalité précise."""
    if modality not in MODELS:
        raise HTTPException(404, "Modalité inconnue.")
    return await _run_analysis(modality, file)


@app.post("/api/image/analyze")
async def analyze_image(file: UploadFile = File(...)) -> dict[str, Any]:
    """Route dédiée à l'analyse image (DINOv2-Large-RINE ou fallback ONNX + occlusion)."""
    return await _run_analysis("image", file)


@app.post("/api/audio/analyze")
async def analyze_audio(file: UploadFile = File(...)) -> dict[str, Any]:
    """Route dédiée à l'analyse audio (ResNet-18 Log-Mel + occlusion)."""
    return await _run_analysis("audio", file)


@app.post("/api/video/analyze")
async def analyze_video(file: UploadFile = File(...)) -> dict[str, Any]:
    """Route dédiée à l'analyse vidéo (YuNet + GenD CLIP ViT-L/14 + occlusion)."""
    return await _run_analysis("video", file)
