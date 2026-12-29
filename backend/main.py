"""Minimal FastAPI server for the DeepFake Detector mobile app.

Routes:
- GET  /api/status          -> availability of text, image, audio and video models
- POST /api/text/analyze    -> AI-generated text detection with word-level explanations
- POST /api/analyze         -> auto-detects image, audio or video by file extension
- POST /api/image/analyze   -> dedicated image endpoint (ONNX model + occlusion map)
- POST /api/audio/analyze   -> dedicated audio endpoint (Wav2Vec2 XLS-R 300M + occlusion)
- POST /api/video/analyze   -> dedicated video endpoint (YuNet faces + GenD CLIP ViT-L/14)
"""

from __future__ import annotations

import logging
from pathlib import Path
import tempfile
import time
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from services.audio import (
    AUDIO_CHECKPOINT_NAME,
    AUDIO_MODEL_NAME,
    AudioDecodeError,
    AudioModelUnavailableError,
    audio_checkpoint_path,
    predict_audio,
)
from services.image import (
    IMAGE_MODEL_NAME,
    MODEL_PATH as IMAGE_MODEL_PATH,
    ImageDecodeError,
    ImageModelUnavailableError,
    image_model_path,
    predict_image,
)
from services.text import (
    TEXT_MODEL_FILE,
    TEXT_MODEL_NAME,
    TextInputError,
    TextModelUnavailableError,
    predict_text,
    text_limits,
)
from services.video import (
    CHECKPOINT_CANDIDATES as VIDEO_CHECKPOINT_CANDIDATES,
    MAX_SAMPLED_FRAMES,
    ModelUnavailableError as VideoModelUnavailableError,
    VideoDecodeError,
    checkpoint_paths as video_checkpoint_paths,
    predict_video,
)


logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 20 * 1024 * 1024   # 20 MB
MAX_AUDIO_BYTES = 50 * 1024 * 1024   # 50 MB
MAX_VIDEO_BYTES = 500 * 1024 * 1024  # 500 MB
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".opus", ".flac", ".m4a", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}

app = FastAPI(
    title="DeepFake Detector API",
    description="API d'analyse multimodale (texte, image, audio & vidéo) pour l'application mobile React Native.",
    version="1.0.0",
)

# Mobile clients (Expo / React Native) call this API over LAN or HTTPS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str


async def _save_upload_to_temp(upload: UploadFile, max_bytes: int, prefix: str) -> tuple[Path, str]:
    filename = upload.filename or "upload"
    extension = Path(filename).suffix.lower()

    total_bytes = 0
    with tempfile.NamedTemporaryFile(prefix=prefix, suffix=extension, delete=False) as tmp:
        temp_path = Path(tmp.name)
        while chunk := await upload.read(1024 * 1024):
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                temp_path.unlink(missing_ok=True)
                limit_mb = max_bytes // (1024 * 1024)
                raise HTTPException(status_code=413, detail=f"Fichier trop volumineux (limite : {limit_mb} Mo).")
            tmp.write(chunk)

    if total_bytes == 0:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Le fichier envoyé est vide.")

    return temp_path, filename


async def _run_image_analysis(upload: UploadFile) -> dict[str, Any]:
    extension = Path(upload.filename or "").suffix.lower()
    if extension not in IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".").upper() for e in IMAGE_EXTENSIONS))
        raise HTTPException(status_code=415, detail=f"Format image non supporté. Formats acceptés : {allowed}.")

    temp_path, filename = await _save_upload_to_temp(upload, MAX_IMAGE_BYTES, prefix="df-image-")
    started_at = time.perf_counter()
    try:
        result = await run_in_threadpool(predict_image, temp_path)
        result["elapsed_seconds"] = round(time.perf_counter() - started_at, 3)
        result["filename"] = filename
        return result
    except ImageDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageModelUnavailableError as exc:
        logger.exception("Modèle image indisponible.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur interne pendant l'analyse image de %s", filename)
        raise HTTPException(status_code=500, detail="Erreur interne pendant l'analyse image.") from exc
    finally:
        temp_path.unlink(missing_ok=True)


async def _run_audio_analysis(upload: UploadFile) -> dict[str, Any]:
    extension = Path(upload.filename or "").suffix.lower()
    if extension not in AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".").upper() for e in AUDIO_EXTENSIONS))
        raise HTTPException(status_code=415, detail=f"Format audio non supporté. Formats acceptés : {allowed}.")

    temp_path, filename = await _save_upload_to_temp(upload, MAX_AUDIO_BYTES, prefix="df-audio-")
    started_at = time.perf_counter()
    try:
        result = await run_in_threadpool(predict_audio, temp_path)
        result["elapsed_seconds"] = round(time.perf_counter() - started_at, 3)
        result["filename"] = filename
        return result
    except AudioDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AudioModelUnavailableError as exc:
        logger.exception("Modèle audio indisponible.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur interne pendant l'analyse audio de %s", filename)
        raise HTTPException(status_code=500, detail="Erreur interne pendant l'analyse audio.") from exc
    finally:
        temp_path.unlink(missing_ok=True)


async def _run_video_analysis(upload: UploadFile) -> dict[str, Any]:
    extension = Path(upload.filename or "").suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".").upper() for e in VIDEO_EXTENSIONS))
        raise HTTPException(status_code=415, detail=f"Format vidéo non supporté. Formats acceptés : {allowed}.")

    temp_path, filename = await _save_upload_to_temp(upload, MAX_VIDEO_BYTES, prefix="df-video-")
    started_at = time.perf_counter()
    try:
        result = await run_in_threadpool(predict_video, temp_path)
        result["elapsed_seconds"] = round(time.perf_counter() - started_at, 3)
        result["filename"] = filename
        result["max_sampled_frames"] = MAX_SAMPLED_FRAMES
        return result
    except VideoDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VideoModelUnavailableError as exc:
        logger.exception("Modèles vidéo indisponibles.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur interne pendant l'analyse vidéo de %s", filename)
        raise HTTPException(status_code=500, detail="Erreur interne pendant l'analyse vidéo.") from exc
    finally:
        temp_path.unlink(missing_ok=True)


@app.get("/api/status")
def status() -> dict[str, Any]:
    audio_path = audio_checkpoint_path()
    video_paths = video_checkpoint_paths()

    audio_models = [
        {
            "name": AUDIO_MODEL_NAME,
            "available": audio_path is not None,
            "file": audio_path.name if audio_path else AUDIO_CHECKPOINT_NAME,
        }
    ]
    image_models = [
        {"name": IMAGE_MODEL_NAME, "available": image_model_path() is not None, "file": IMAGE_MODEL_PATH.name}
    ]
    video_models = [
        {
            "name": name,
            "available": video_paths[name] is not None,
            "file": video_paths[name].name if video_paths[name] else VIDEO_CHECKPOINT_CANDIDATES[name][0],
        }
        for name in VIDEO_CHECKPOINT_CANDIDATES
    ]
    limits = text_limits()
    text_models = [
        {"name": TEXT_MODEL_NAME, "available": bool(limits), "file": TEXT_MODEL_FILE}
    ]
    return {
        "text_ready": bool(limits),
        "image_ready": all(m["available"] for m in image_models),
        "audio_ready": all(m["available"] for m in audio_models),
        "video_ready": all(m["available"] for m in video_models),
        "text_limits": limits,
        "models": {"text": text_models, "image": image_models, "audio": audio_models, "video": video_models},
    }


@app.post("/api/text/analyze")
def analyze_text(request: TextRequest) -> dict[str, Any]:
    started_at = time.perf_counter()
    try:
        result = predict_text(request.text)
    except TextInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TextModelUnavailableError as exc:
        logger.exception("Modèle texte indisponible.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur interne pendant l'analyse du texte")
        raise HTTPException(status_code=500, detail="Erreur interne pendant l'analyse du texte.") from exc
    result["elapsed_seconds"] = round(time.perf_counter() - started_at, 3)
    return result


@app.post("/api/image/analyze")
async def analyze_image(file: UploadFile = File(...)) -> dict[str, Any]:
    return await _run_image_analysis(file)


@app.post("/api/audio/analyze")
async def analyze_audio(file: UploadFile = File(...)) -> dict[str, Any]:
    return await _run_audio_analysis(file)


@app.post("/api/video/analyze")
async def analyze_video(file: UploadFile = File(...)) -> dict[str, Any]:
    return await _run_video_analysis(file)


@app.post("/api/analyze")
async def analyze_media(file: UploadFile = File(...)) -> dict[str, Any]:
    """Unified endpoint: routes automatically to image, audio or video based on file extension."""
    extension = Path(file.filename or "").suffix.lower()
    if extension in IMAGE_EXTENSIONS:
        return await _run_image_analysis(file)
    if extension in AUDIO_EXTENSIONS:
        return await _run_audio_analysis(file)
    if extension in VIDEO_EXTENSIONS:
        return await _run_video_analysis(file)
    supported = ", ".join(sorted(e.lstrip(".").upper() for e in (IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS)))
    raise HTTPException(status_code=415, detail=f"Format non supporté. Formats acceptés : {supported}.")
