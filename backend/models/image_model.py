"""Modèle IMAGE : EfficientNet-B0 + Grad-CAM (autonome).

Prérequis :
  - backend/weights/effb0_faces.pt
  - architecture : timm efficientnet_b0, num_classes=2
  - classes      : {'fake': 0, 'real': 1}  ->  score = P(fake)
  - prétraitement: EXIF + Resize((224, 224)) + ToTensor + Normalize(ImageNet)
  - Grad-CAM     : couche model.conv_head, cible = classe 0 (fake)
"""
import base64
import io
import threading
from pathlib import Path

import timm
import torch
from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

from .fusion import build_response, verdict_from_score

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "effb0_faces.pt"
DEVICE = None  # None = auto ("cuda" si dispo, sinon "cpu")

IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FAKE_CLASS = 0

_eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

_model = None
_device = None
_lock = threading.Lock()  # Grad-CAM pose des hooks sur le modèle : un appel à la fois


def is_ready() -> bool:
    return WEIGHTS.exists()


def model_status() -> list[dict]:
    return [
        {
            "name": "EfficientNet-B0-Faces",
            "available": WEIGHTS.exists(),
            "file": WEIGHTS.name,
        }
    ]


def _get_model():
    global _model, _device
    if _model is None:
        if not WEIGHTS.exists():
            raise HTTPException(
                503,
                f"Poids image introuvables ({WEIGHTS.name}). Place effb0_faces.pt dans backend/weights/.",
            )
        _device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
        model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
        state = torch.load(str(WEIGHTS), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        _model = model.to(_device).eval()
        print(f"[image_model] modèle chargé sur {_device}")
    return _model, _device


def _denorm(t: torch.Tensor):
    """Tenseur normalisé (3, H, W) -> image float [0, 1] (H, W, 3)."""
    m = torch.tensor(MEAN).view(3, 1, 1)
    s = torch.tensor(STD).view(3, 1, 1)
    return (t.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def _fiabilite_image(width: int, height: int) -> str:
    min_dim = min(width, height)
    if min_dim >= 224:
        return "elevee"
    if min_dim >= 128:
        return "moyenne"
    return "faible"


def _build_explanation(score: float, fiabilite: str) -> str:
    verdict = verdict_from_score(score)
    pct = round(score * 100)
    if verdict == "genere":
        base = f"Indice élevé de génération artificielle ({pct} %)."
    elif verdict == "reel":
        base = f"Peu d'indices de génération artificielle détectés ({pct} %)."
    else:
        base = f"Résultat incertain ({pct} %) : vérifiez la source du média."

    note = " La carte Grad-CAM surligne les zones ayant le plus influencé le modèle (EfficientNet-B0)."
    if fiabilite == "faible":
        note += " Attention : résolution faible, fiabilité réduite."
    return base + note + " Estimation probabiliste, pas une preuve absolue."


def analyze(data: bytes, filename: str | None = None) -> dict:
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Image illisible ou format non supporté.")

    fiabilite = _fiabilite_image(*img.size)

    with _lock:
        model, device = _get_model()
        x = _eval_tf(img).unsqueeze(0).to(device)

        with torch.no_grad():
            score = torch.softmax(model(x), dim=1)[0, FAKE_CLASS].item()

        with GradCAM(model=model, target_layers=[model.conv_head]) as cam:
            heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(FAKE_CLASS)])[0]

    overlay = show_cam_on_image(_denorm(x[0]), heat, use_rgb=True)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")

    return build_response(
        modalite="image",
        score=score,
        fiabilite=fiabilite,
        heatmap=base64.b64encode(buf.getvalue()).decode(),
        explication=_build_explanation(score, fiabilite),
        stub=False,
        models={"EfficientNet-B0-Faces": score},
        device=str(device),
        filename=filename,
    )
