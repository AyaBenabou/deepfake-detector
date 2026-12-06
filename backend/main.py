"""API REST stateless de détection de deepfakes (image / vidéo / audio)."""
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from models import audio_model, image_model, video_model

app = FastAPI(title="SynthScan API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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
MAX_MB = {"image": 20, "video": 100, "audio": 25}


def detect_modality(file: UploadFile) -> str:
    ctype = (file.content_type or "").split("/")[0]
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
    return await run_in_threadpool(MODELS[modality].analyze, data)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": {name: mod.is_ready() for name, mod in MODELS.items()},
    }


@app.post("/analyze")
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
