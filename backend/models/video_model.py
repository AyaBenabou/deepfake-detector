"""Face deepfake detection in videos: YuNet finds the faces, GenD scores them.

1. 32 frames spread over the video are searched for faces; the largest face of each is kept.
2. 8 of these faces, spread over the video, are aligned on the eyes, nose and mouth, then scored.
3. The mean margin is converted into a probability by a calibration fitted on videos that are
   neither in the training set nor in the test set.
4. The face weighing most in favour of the result is explained by occlusion.

Changing the crop, the number of faces or the mean invalidates the calibration.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tempfile
import threading
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image

from .attribution import build_check, overlay, supporting_cells
from .fusion import build_response


BACKEND_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BACKEND_DIR / "weights"
SEARCH_DIRS = (WEIGHTS_DIR, BACKEND_DIR / "models")

MODEL_PATH = WEIGHTS_DIR / "gend_clip_l14.xml"
FACE_DETECTOR_PATH = WEIGHTS_DIR / "face_detection_yunet.onnx"
MODEL_NAME = "GenD (CLIP ViT-L/14)"
CHECKPOINT_CANDIDATES = {
    MODEL_NAME: (MODEL_PATH.name,),
    "YuNet (visages)": (FACE_DETECTOR_PATH.name,),
}

SEARCHED_FRAMES = 32
MAX_SAMPLED_FRAMES = 8
OCCLUSION_GRID = 4
BATCH_SIZE = 4
# Seeking is slower than reading on short videos, and much faster on long ones.
SEQUENTIAL_LIMIT = 1500

FACE_CONFIDENCE = 0.6
DETECTION_SIDE = 640
IMAGE_SIZE = 224
MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)
# Eyes, nose and mouth corners in the aligned crop, as in the training of GenD.
LANDMARKS = np.array([[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]], dtype=np.float32)
CROP_SCALE = 1.3

# Platt scaling fitted on 160 development videos (Celeb-DF v2 and DFDC, half real, half fake).
CALIBRATION_SLOPE = 1.157
CALIBRATION_BIAS = 0.192
REAL_THRESHOLD = 0.4
FAKE_THRESHOLD = 0.6

INFERENCE_LOCK = threading.Lock()


class VideoDecodeError(Exception):
    """Raised when a video cannot be decoded or contains nothing the model can analyse."""


class ModelUnavailableError(Exception):
    """Raised when a model file is missing or cannot be loaded."""


def _find_model_file(filename: str) -> Path | None:
    for directory in SEARCH_DIRS:
        candidate = directory / filename
        if candidate.suffix == ".xml":
            if candidate.is_file() and candidate.with_suffix(".bin").is_file():
                return candidate
        elif candidate.is_file():
            return candidate
    return None


def checkpoint_paths() -> dict[str, Path | None]:
    return {
        name: _find_model_file(filename)
        for name, (filename,) in CHECKPOINT_CANDIDATES.items()
    }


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


@lru_cache(maxsize=1)
def load_model() -> Any:
    """Return the compiled network: [N, 3, 224, 224] -> margins [N]."""
    paths = checkpoint_paths()
    missing = [name for name, path in paths.items() if path is None]
    if missing:
        raise ModelUnavailableError(
            f"Modèle vidéo manquant : {', '.join(missing)}. "
            "Depuis backend/, lancez : python scripts/install_video_model.py"
        )
    model_path = paths[MODEL_NAME]
    assert model_path is not None
    try:
        import openvino as ov

        # The rounding of 16-bit or 8-bit inference shifts the margins, hence the calibration.
        return ov.Core().compile_model(str(model_path), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    except Exception as exc:
        raise ModelUnavailableError(f"Impossible de charger {model_path.name}.") from exc


def score_faces(faces: np.ndarray) -> np.ndarray:
    """Margins (above 0 = towards "fake") of uint8 RGB faces [N, 224, 224, 3]."""
    model = load_model()
    inputs = ((faces.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)
    return np.concatenate(
        [model(inputs[start : start + BATCH_SIZE])[0].copy() for start in range(0, len(inputs), BATCH_SIZE)]
    )


def to_probability(margin: float) -> float:
    return float(1 / (1 + np.exp(-(CALIBRATION_SLOPE * margin + CALIBRATION_BIAS))))


def _open(path: str | Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoDecodeError("Le fichier n’a pas pu être ouvert comme vidéo.")
    return capture


def _count_frames(path: str | Path) -> int:
    capture = _open(path)
    count = 0
    while capture.grab():
        count += 1
    capture.release()
    return count


def read_frames(path: str | Path) -> tuple[list[tuple[float, np.ndarray]], float]:
    """Return ([(time in seconds, BGR frame)], duration in seconds)."""
    capture = _open(path)
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            frame_count = _count_frames(path)
        if frame_count <= 0:
            raise VideoDecodeError("La vidéo ne contient aucune image décodable.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 0.0

        count = min(frame_count, SEARCHED_FRAMES)
        wanted = np.unique(np.linspace(0, frame_count - 1, num=count, dtype=np.int64)).tolist()
        frames = []
        position = 0
        for index in wanted:
            if frame_count > SEQUENTIAL_LIMIT:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            else:
                while position < index and capture.grab():
                    position += 1
                if position < index:
                    break
                position += 1
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append((index / fps if fps else 0.0, frame))
        if not frames:
            raise VideoDecodeError("Aucune image n’a pu être extraite de cette vidéo.")
        return frames, frame_count / fps if fps else 0.0
    finally:
        capture.release()


def _align(frame: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    """Crop the face at its native size with the eyes, nose and mouth at fixed places."""
    pairs = np.triu_indices(5, 1)

    def mean_distance(p: np.ndarray) -> float:
        return float(np.mean(np.linalg.norm(p[:, None] - p[None], axis=-1)[pairs]))

    side = max(int(round(mean_distance(points) / mean_distance(LANDMARKS) * CROP_SCALE)), 16)
    target = (LANDMARKS * side + side * (CROP_SCALE - 1) / 2) / CROP_SCALE
    matrix, _ = cv2.estimateAffinePartial2D(points, target.astype(np.float32), method=cv2.LMEDS)
    if matrix is None:
        return None
    crop = cv2.warpAffine(frame, matrix, (side, side), flags=cv2.INTER_LINEAR)
    resized = Image.fromarray(crop[:, :, ::-1]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    return np.asarray(resized)


def find_faces(frames: list[tuple[float, np.ndarray]]) -> list[tuple[float, np.ndarray]]:
    """Return [(time, aligned RGB face)]: the largest face of every frame that has one."""
    detector_path = checkpoint_paths()["YuNet (visages)"] or FACE_DETECTOR_PATH
    detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320), FACE_CONFIDENCE)
    faces = []
    for time, frame in frames:
        scale = min(1.0, DETECTION_SIDE / max(frame.shape[:2]))
        small = frame
        if scale < 1:
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        detector.setInputSize((small.shape[1], small.shape[0]))
        found = detector.detect(small)[1]
        if found is None:
            continue
        largest = max(found, key=lambda face: face[2] * face[3]) / scale
        face = _align(frame, largest[4:14].reshape(5, 2).astype(np.float32))
        if face is not None:
            faces.append((time, face))
    return faces


def select_faces(faces: list[tuple[float, np.ndarray]]) -> list[tuple[float, np.ndarray]]:
    """Keep at most MAX_SAMPLED_FRAMES faces, spread over the video."""
    if len(faces) <= MAX_SAMPLED_FRAMES:
        return faces
    step = len(faces) / MAX_SAMPLED_FRAMES
    return [faces[int((i + 0.5) * step)] for i in range(MAX_SAMPLED_FRAMES)]


def _hide(face: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Replace the given cells of the grid by the mean colour of the face."""
    side = IMAGE_SIZE // OCCLUSION_GRID
    hidden = face.copy()
    hidden[np.kron(cells, np.ones((side, side), dtype=bool))] = face.mean(axis=(0, 1)).round()
    return hidden


def _explain(face: np.ndarray, margin: float, frame: dict[str, float], towards_ai: bool) -> dict[str, Any]:
    """Hide each region of the face, run the model again and map the change of the margin."""
    count = OCCLUSION_GRID**2
    each_cell = np.eye(count, dtype=bool).reshape(count, OCCLUSION_GRID, OCCLUSION_GRID)
    without = score_faces(np.stack([_hide(face, cell) for cell in each_cell]))
    influence = (margin - without).reshape(OCCLUSION_GRID, OCCLUSION_GRID)

    cells = supporting_cells(influence, towards_ai)
    after = to_probability(float(score_faces(_hide(face, cells)[None])[0]))
    return {
        "method": "occlusion",
        "unit": "log-odds",
        "heatmaps": [
            {
                "image": overlay(face, influence, float(np.abs(influence).max())),
                "mime": "image/jpeg",
                "width": IMAGE_SIZE,
                "height": IMAGE_SIZE,
                "t": frame["t"],
                "score": frame["score"],
            }
        ],
        "check": build_check(frame["score"], after, cells, towards_ai),
    }


def _label(score: float) -> str:
    if score >= FAKE_THRESHOLD:
        return "probablement généré"
    if score <= REAL_THRESHOLD:
        return "probablement réel"
    return "incertain"


def _verdict(score: float) -> str:
    if score >= FAKE_THRESHOLD:
        return "genere"
    if score <= REAL_THRESHOLD:
        return "reel"
    return "incertain"


def score_video(video_path: str | Path) -> dict[str, Any]:
    """Score a video without explaining it."""
    with INFERENCE_LOCK:
        load_model()
    images, duration_seconds = read_frames(video_path)
    selected = select_faces(find_faces(images))
    if not selected:
        raise VideoDecodeError(
            "Aucun visage net n’a été trouvé dans cette vidéo. Le modèle vidéo analyse uniquement les visages."
        )
    faces = np.stack([face for _, face in selected])
    with INFERENCE_LOCK:
        margins = score_faces(faces)
    return {
        "score": to_probability(float(margins.mean())),
        "times": [time for time, _ in selected],
        "faces": faces,
        "margins": margins,
        "duration_seconds": duration_seconds,
    }


def predict_video(video_path: str | Path, filename: str | None = None) -> dict[str, Any]:
    analysis = score_video(video_path)
    score, margins = analysis["score"], analysis["margins"]
    frames = [
        {"t": round(time, 2), "score": round(to_probability(float(margin)), 4)}
        for time, margin in zip(analysis["times"], margins)
    ]
    towards_ai = score >= 0.5
    top = int(margins.argmax() if towards_ai else margins.argmin())
    with INFERENCE_LOCK:
        explanation = _explain(analysis["faces"][top], float(margins[top]), frames[top], towards_ai)

    label = _label(score)
    suspect_count = sum(frame["score"] >= FAKE_THRESHOLD for frame in frames)
    summary = {
        "probablement généré": "la moyenne est au-dessus de ce seuil.",
        "probablement réel": "la moyenne reste sous le seuil réel.",
        "incertain": "la moyenne se situe entre les deux seuils, vérification humaine conseillée.",
    }[label]
    fiabilite = "elevee" if len(frames) >= 6 else ("moyenne" if len(frames) >= 3 else "faible")
    heatmap_b64 = explanation["heatmaps"][0]["image"] if explanation.get("heatmaps") else None

    return build_response(
        modalite="video",
        score=score,
        fiabilite=fiabilite,
        heatmap=heatmap_b64,
        segments=[],
        segments_suspects=[],
        explication=f"{suspect_count} visage(s) sur {len(frames)} dépassent le seuil IA ; {summary}",
        explanation=explanation,
        thresholds={"human": REAL_THRESHOLD, "ai": FAKE_THRESHOLD},
        stub=False,
        duration_seconds=analysis["duration_seconds"],
        sampled_frames=len(frames),
        frames=frames,
        models={MODEL_NAME: score},
        device="cpu",
        filename=filename,
        label_override=label,
        verdict_override=_verdict(score),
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
