"""Modèle IMAGE : DINOv2-Large Multi-Couches (RINE) + Explicabilité forensique (autonome).

Prérequis :
  - backend/weights/server_dinov2_l_merged.pt
  - classes      : {'fake': 0, 'real': 1}  ->  score = P(fake) calibré (centré sur 0.50)
  - Heatmap      : Grad-CAM ViT mi-profondeur (blocs -12/-10 sur ViT-Large) avec masquage
                   des artifact/register tokens à forte norme (Darcet et al., ICLR 2024),
                   calculé sur marge signée (logit_fake - logit_real) via backward partiel
                   (CPU ~2.5s / GPU TTA 2 vues).
  - Calibration  : intensité de la carte et contours blancs modulés par le verdict
                   (aucun foyer rouge/contour blanc lorsque verdict == 'reel').
  - Explicabilité texte : adaptée aux 3 verdicts (reel / incertain / genere), sans ratio
                          chaud/froid sensible au bokeh, avec métadonnées EXIF/C2PA et
                          netteté globale (Laplacien / FFT HF).
"""
from __future__ import annotations

from functools import lru_cache
import base64
import io
import math
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import HTTPException
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

from .attribution import build_check, overlay, supporting_cells
from .fusion import SEUIL_GENERE, SEUIL_REEL, build_response, verdict_from_score

BACKEND_DIR = Path(__file__).resolve().parent.parent
WEIGHTS = BACKEND_DIR / "weights" / "server_dinov2_l_merged.pt"
ONNX_CANDIDATES = (
    BACKEND_DIR / "weights" / "mobile_detector_int8.onnx",
    BACKEND_DIR / "models" / "mobile_detector_int8.onnx",
    BACKEND_DIR.parent / "mobile" / "assets" / "models" / "mobile_detector_int8.onnx",
)
MODEL_PATH = ONNX_CANDIDATES[0]
IMAGE_MODEL_NAME = "Détecteur image INT8"
ONNX_IMAGE_SIZE = 224
ONNX_PATCH = 56
ONNX_STRIDE = 28
ONNX_CELL = ONNX_STRIDE
ONNX_MAX_PIXELS = 50_000_000
ONNX_DISPLAY_SIZE = 512
_ONNX_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
_ONNX_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
_ONNX_LOAD_LOCK = threading.Lock()
DEVICE = None  # None = auto ("cuda" si dispo, sinon "cpu")


class ImageDecodeError(Exception):
    """Raised when an uploaded image cannot be decoded."""


class ImageModelUnavailableError(Exception):
    """Raised when the fallback ONNX image model is missing or cannot be loaded."""

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FAKE_CLASS = 0

_AI_META_PATTERNS = [
    ("c2pa", "Signature C2PA détectée"),
    ("jumb", "Bloc provenance JUMBF/C2PA"),
    ("trainedalgorithmicmedia", "Tag IPTC TrainedAlgorithmicMedia (IA générative)"),
    ("compositewithtrainedalgorithmicmedia", "Tag IPTC retouche/composite IA"),
    ("google ai", "Marqueur Google AI"),
    ("gemini", "Marqueur Gemini"),
    ("imagen", "Marqueur Imagen"),
    ("midjourney", "Marqueur Midjourney"),
    ("dall-e", "Marqueur DALL-E"),
    ("openai", "Marqueur OpenAI"),
    ("stable diffusion", "Marqueur Stable Diffusion"),
    ("comfyui", "Marqueur ComfyUI"),
    ("automatic1111", "Marqueur Automatic1111"),
    ("flux", "Marqueur Flux"),
]

_model = None
_device = None
_eval_tf = None
_img_size = 252
_temperature = 1.0
_logit_shift = 0.0
_target_blocks: list[int] | None = None
_lock = threading.Lock()


class MultiLayerPatchAttentionHead(nn.Module):
    """Tête RINE multi-couches + pooling spatial par attention."""

    def __init__(self, embed_dim: int, num_layers: int = 3, num_classes: int = 2, dropout: float = 0.15):
        super().__init__()
        self.num_layers = num_layers
        self.cls_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.norm_patch = nn.LayerNorm(embed_dim)
        self.attn_scorer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 1),
        )
        in_dim = embed_dim * (num_layers + 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, cls_list: list[torch.Tensor], spatial_last: torch.Tensor):
        cls_feats = [norm(c) for norm, c in zip(self.cls_norms, cls_list)]
        b, d, h, w = spatial_last.shape
        patch_toks = self.norm_patch(spatial_last.flatten(2).transpose(1, 2))
        attn_w = torch.softmax(self.attn_scorer(patch_toks).squeeze(-1), dim=-1)
        pooled_patch = torch.bmm(attn_w.unsqueeze(1), patch_toks).squeeze(1)
        feat = torch.cat(cls_feats + [pooled_patch], dim=-1)
        logits = self.classifier(feat)
        return logits, attn_w.view(b, h, w)


class ServerDeepfakeDetector(nn.Module):
    def __init__(
        self,
        model_name: str,
        img_size: int = 252,
        layer_indices: list[int] | None = None,
        num_classes: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.model_name = model_name
        self.img_size = img_size
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0, img_size=img_size)
        n_blocks = len(self.backbone.blocks)
        if layer_indices is None:
            self.layer_indices = [-9, -5, -1] if n_blocks >= 20 else [-5, -3, -1]
        else:
            self.layer_indices = [i for i in layer_indices if -n_blocks <= i < n_blocks] or [-1]
        self.embed_dim = self.backbone.num_features
        self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 1)
        self.head = MultiLayerPatchAttentionHead(
            self.embed_dim,
            num_layers=len(self.layer_indices),
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward_with_map(self, x: torch.Tensor):
        _, inters = self.backbone.forward_intermediates(
            x,
            indices=self.layer_indices,
            return_prefix_tokens=True,
            norm=True,
        )
        cls_list = [pref[:, 0] for (_, pref) in inters]
        spatial_last = inters[-1][0]
        return self.head(cls_list, spatial_last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_map(x)
        return logits


def image_model_path() -> Path | None:
    for candidate in ONNX_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def _load_onnx_session() -> ort.InferenceSession:
    path = image_model_path()
    if path is None:
        raise ImageModelUnavailableError(f"Modèle image manquant : {MODEL_PATH.name}")
    try:
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ImageModelUnavailableError(f"Impossible de charger {path.name}.") from exc


def load_session() -> ort.InferenceSession:
    with _ONNX_LOAD_LOCK:
        return _load_onnx_session()


def fake_margin(session: ort.InferenceSession, pixels: np.ndarray) -> float:
    """Logit(fake) - logit(real) for one [224, 224, 3] image in [0, 1]."""
    tensor = ((pixels - _ONNX_MEAN) / _ONNX_STD).transpose(2, 0, 1)[None].astype(np.float32)
    logits = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
    return float(logits[FAKE_CLASS] - logits[1 - FAKE_CLASS])


def _onnx_probability(margin: float) -> float:
    return float(1.0 / (1.0 + np.exp(-margin)))


def occlusion_map(session: ort.InferenceSession, pixels: np.ndarray, margin: float) -> np.ndarray:
    """Influence of each cell: mean drop of the margin over the patches hiding it."""
    size = ONNX_IMAGE_SIZE // ONNX_CELL
    span = ONNX_PATCH // ONNX_CELL
    total = np.zeros((size, size))
    count = np.zeros((size, size))
    fill = pixels.mean(axis=(0, 1))
    for row in range(size - span + 1):
        for column in range(size - span + 1):
            hidden = pixels.copy()
            hidden[row * ONNX_CELL : row * ONNX_CELL + ONNX_PATCH, column * ONNX_CELL : column * ONNX_CELL + ONNX_PATCH] = fill
            drop = margin - fake_margin(session, hidden)
            total[row : row + span, column : column + span] += drop
            count[row : row + span, column : column + span] += 1
    return total / count


def _open_image_path(path: str | Path) -> Image.Image:
    try:
        with Image.open(path) as source:
            if source.width * source.height > ONNX_MAX_PIXELS:
                raise ImageDecodeError("Image trop grande : 50 mégapixels maximum.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except ImageDecodeError:
        raise
    except Exception as exc:
        raise ImageDecodeError("Impossible de décoder cette image. Utilisez un fichier JPG, PNG ou WEBP.") from exc


def _onnx_score_to_label(score: float) -> str:
    if score >= SEUIL_GENERE:
        return "probablement généré"
    if score <= SEUIL_REEL:
        return "probablement réel"
    return "incertain"


def predict_image(path: str | Path, filename: str | None = None) -> dict:
    """Fallback inference using mobile_detector_int8.onnx explained by occlusion."""
    session = load_session()
    image = _open_image_path(path)
    resized = image.resize((ONNX_IMAGE_SIZE, ONNX_IMAGE_SIZE), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0

    margin = fake_margin(session, pixels)
    score = _onnx_probability(margin)
    towards_ai = score >= 0.5
    influence = occlusion_map(session, pixels, margin)

    cells = supporting_cells(influence, towards_ai)
    masked = pixels.copy()
    masked[np.kron(cells, np.ones((ONNX_CELL, ONNX_CELL), dtype=bool))] = pixels.mean(axis=(0, 1))
    score_after = _onnx_probability(fake_margin(session, masked))

    display = image.copy()
    display.thumbnail((ONNX_DISPLAY_SIZE, ONNX_DISPLAY_SIZE))
    heatmap_b64 = overlay(np.asarray(display), influence, float(np.abs(influence).max()))
    fiabilite = _fiabilite_image(image.width, image.height)

    return build_response(
        modalite="image",
        score=score,
        fiabilite=fiabilite,
        heatmap=heatmap_b64,
        explication=(
            "Chaque zone de l'image a été masquée tour à tour pour mesurer son effet sur la réponse du modèle "
            "(fallback ONNX INT8 : poids serveur DINOv2-Large absents)."
        ),
        explanation={
            "method": "occlusion",
            "unit": "log-odds",
            "heatmaps": [
                {
                    "image": heatmap_b64,
                    "mime": "image/jpeg",
                    "width": display.width,
                    "height": display.height,
                }
            ],
            "check": build_check(score, score_after, cells, towards_ai),
        },
        thresholds={"human": SEUIL_REEL, "ai": SEUIL_GENERE},
        stub=False,
        width=image.width,
        height=image.height,
        models={IMAGE_MODEL_NAME: score},
        device="cpu",
        filename=filename,
        label_override=_onnx_score_to_label(score),
    )


def is_ready() -> bool:
    return WEIGHTS.exists() or image_model_path() is not None


def model_status() -> list[dict]:
    onnx_path = image_model_path()
    return [
        {
            "name": "DINOv2-Large-RINE",
            "available": WEIGHTS.exists(),
            "file": WEIGHTS.name,
        },
        {
            "name": IMAGE_MODEL_NAME,
            "available": onnx_path is not None,
            "file": onnx_path.name if onnx_path else MODEL_PATH.name,
        },
    ]


def _get_model():
    global _model, _device, _eval_tf, _img_size, _temperature, _logit_shift, _target_blocks
    if _model is None:
        if not WEIGHTS.exists():
            raise HTTPException(
                503,
                f"Poids image introuvables ({WEIGHTS.name}). Place server_dinov2_l_merged.pt dans backend/weights/.",
            )
        _device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
        model_name = ckpt.get("model_name", "vit_large_patch14_dinov2.lvd142m")
        _img_size = int(ckpt.get("img_size", 252))
        layer_indices = ckpt.get("layer_indices", [-9, -5, -1])
        head_dropout = float(ckpt.get("head_dropout", 0.15))
        _temperature = float(ckpt.get("temperature", 1.0))
        _logit_shift = float(ckpt.get("logit_shift", 0.0))

        model = ServerDeepfakeDetector(
            model_name=model_name,
            img_size=_img_size,
            layer_indices=layer_indices,
            num_classes=2,
            dropout=head_dropout,
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if hasattr(model.backbone, "set_grad_checkpointing"):
            model.backbone.set_grad_checkpointing(False)
        model = model.to(_device).eval()

        # Blocs mi-profondeur avant l'apparition des register/artifact tokens (Darcet et al., ICLR 2024)
        n_blocks = len(model.backbone.blocks)
        if n_blocks >= 16:
            _target_blocks = [n_blocks - 12, n_blocks - 10]
        else:
            _target_blocks = [max(0, n_blocks - 6), max(0, n_blocks - 4)]

        # Gèle les blocs précoces pour stopper le backward à min(_target_blocks)
        for p in model.parameters():
            p.requires_grad_(False)
        for i in range(min(_target_blocks), n_blocks):
            for p in model.backbone.blocks[i].parameters():
                p.requires_grad_(True)
        for p in model.head.parameters():
            p.requires_grad_(True)

        _model = model

        _eval_tf = transforms.Compose([
            transforms.Resize((_img_size, _img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
        print(
            f"[image_model] {model_name} chargé sur {_device} "
            f"(img_size={_img_size}, layers={layer_indices}, cam_blocks={_target_blocks}, "
            f"T={_temperature:.3f}, shift={_logit_shift:+.3f})"
        )
    return _model, _device


def _fiabilite_image(width: int, height: int) -> str:
    min_dim = min(width, height)
    if min_dim >= 252:
        return "elevee"
    if min_dim >= 128:
        return "moyenne"
    return "faible"


def _normalize_robust(arr: np.ndarray, p_low: float = 5.0, p_high: float = 99.0) -> np.ndarray:
    """Re-normalise dans [0, 1] par percentiles pour éviter les cartes plates ou saturées."""
    a = arr.astype(np.float32)
    lo = float(np.percentile(a, p_low))
    hi = float(np.percentile(a, p_high))
    if hi - lo < 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def _score_calibrated_centered(logits: torch.Tensor) -> float:
    scaled = logits.float() / max(_temperature, 1e-4)
    shifted = scaled + torch.tensor(
        [-0.5 * _logit_shift, 0.5 * _logit_shift],
        device=scaled.device,
        dtype=scaled.dtype,
    )
    return float(torch.softmax(shifted, dim=-1)[FAKE_CLASS].item())


def _inspect_metadata(pil_img: Image.Image, raw_bytes: bytes | None = None) -> dict:
    exif_camera = {}
    try:
        exif = pil_img.getexif()
        if exif:
            for tag_id, val in exif.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if name in (
                    "Make", "Model", "LensModel", "DateTimeOriginal",
                    "FNumber", "ExposureTime", "ISOSpeedRatings", "Software",
                ):
                    exif_camera[name] = str(val)[:80]
    except Exception:
        pass

    ai_hits = []
    if raw_bytes:
        blob = raw_bytes[:512_000].decode("latin-1", errors="ignore").lower()
        for needle, label in _AI_META_PATTERNS:
            if needle in blob and label not in ai_hits:
                ai_hits.append(label)

    has_camera = bool(exif_camera.get("Make") or exif_camera.get("Model"))
    return {"ai_markers": ai_hits, "has_camera_exif": has_camera, "camera_exif": exif_camera}


def _compute_midlayer_gradcam(
    model: ServerDeepfakeDetector,
    x_global: torch.Tensor,
    target_blocks: list[int],
) -> tuple[torch.Tensor, np.ndarray]:
    """Forward + backward partiel sur les blocs mi-profondeur avec masquage des artifact tokens."""
    acts: dict[int, torch.Tensor] = {}
    handles = []

    def _make_hook(idx: int):
        def _fwd(_mod, _inp, out):
            acts[idx] = out
            out.retain_grad()
        return _fwd

    try:
        for idx in target_blocks:
            handles.append(model.backbone.blocks[idx].norm1.register_forward_hook(_make_hook(idx)))
        with torch.enable_grad():
            logits = model(x_global)
            margin = logits[0, FAKE_CLASS] - logits[0, 1 - FAKE_CLASS]
            model.zero_grad(set_to_none=True)
            margin.backward()
    finally:
        for hnd in handles:
            hnd.remove()

    n_prefix = model.num_prefix_tokens
    n_patches = acts[target_blocks[0]].shape[1] - n_prefix
    grid = int(math.isqrt(n_patches))

    cams: list[np.ndarray] = []
    for idx in target_blocks:
        a = acts[idx][0, n_prefix:, :].detach().float()
        g = acts[idx].grad[0, n_prefix:, :].detach().float()

        anorm = a.norm(dim=-1)
        med = anorm.median()
        mad = (anorm - med).abs().median() + 1e-6
        clean = (anorm <= med + 3.0 * mad).float()
        if float(clean.sum().item()) < 4.0:
            clean = torch.ones_like(clean)

        w_c = (g * clean.unsqueeze(-1)).sum(dim=0, keepdim=True) / clean.sum().clamp(min=1.0)
        cam = (F.relu((a * w_c).sum(dim=-1)) * clean).reshape(grid, grid).cpu().numpy().astype(np.float32)
        cams.append(cam / max(float(cam.max()), 1e-8))

    fused = np.mean(cams, axis=0).astype(np.float32)
    fused = cv2.GaussianBlur(fused, (3, 3), 0.8)
    fused_up = cv2.resize(fused, (_img_size, _img_size), interpolation=cv2.INTER_CUBIC)
    heat_rel = _normalize_robust(fused_up, p_low=5.0, p_high=99.0)
    return logits[0].detach(), heat_rel


def _analyze_spatial_forensics(disp_rgb_uint8: np.ndarray) -> dict:
    gray = cv2.cvtColor(disp_rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    hf_mask = dist >= (0.45 * math.sqrt(cy ** 2 + cx ** 2))
    hf_ratio = float(mag[hf_mask].mean() / max(1e-6, mag.mean()))

    residual = gray - cv2.GaussianBlur(gray, (3, 3), 0)
    lap = cv2.Laplacian(residual, cv2.CV_32F)
    lap_var_global = float(lap.var())

    return {
        "fft_hf_ratio": round(hf_ratio, 3),
        "lap_var_global": round(lap_var_global, 2),
    }


def _extract_hot_regions(heat_map: np.ndarray, thr: float = 0.72) -> tuple[list[np.ndarray], list[str], float, float]:
    mask = (heat_map >= thr).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = heat_map.shape
    min_area = 0.008 * h * w
    kept = sorted([c for c in contours if cv2.contourArea(c) >= min_area], key=cv2.contourArea, reverse=True)[:4]

    labels_txt = []
    for c in kept:
        m = cv2.moments(c)
        if m["m00"] <= 0:
            continue
        cx = (m["m10"] / m["m00"]) / w
        cy = (m["m01"] / m["m00"]) / h
        v_pos = "haut" if cy < 0.36 else ("bas" if cy > 0.64 else "centre")
        h_pos = "gauche" if cx < 0.36 else ("droite" if cx > 0.64 else "milieu")
        area_pct = 100.0 * cv2.contourArea(c) / (h * w)
        pos_name = "centre" if (v_pos == "centre" and h_pos == "milieu") else f"{v_pos}-{h_pos}"
        if pos_name == "centre-milieu":
            pos_name = "centre"
        labels_txt.append(f"{pos_name} ({area_pct:.1f} %)")

    active_pct = float((heat_map >= 0.65).mean() * 100.0)
    peak = float(heat_map.max())
    return kept, labels_txt, active_pct, peak


def _build_explanation(
    score: float,
    fiabilite: str,
    views: dict[str, float],
    region_labels: list[str],
    active_pct: float,
    freq: dict,
    meta: dict,
    orig_size: tuple[int, int],
) -> str:
    verdict = verdict_from_score(score)
    pct = round(score * 100)

    view_suffix = ""
    if "center" in views:
        view_suffix = f" (vue globale {round(views['global'] * 100)} % / zoom central {round(views['center'] * 100)} %)"
        if abs(views["global"] - views["center"]) > 0.25:
            view_suffix += " — écart marqué entre vue globale et zoom central (possible retouche locale ou recadrage)"

    if verdict == "genere":
        head = f"Indice élevé de génération artificielle ({pct} %{view_suffix})."
        if region_labels:
            spatial = (
                f" Les régions ayant le plus poussé le modèle vers « généré » se situent vers : "
                f"{', '.join(region_labels)} ({active_pct:.1f} % de surface active)."
            )
        else:
            spatial = (
                " Les indices de génération sont répartis de façon diffuse sur l'image "
                "(typique des générateurs de diffusion récents)."
            )
    elif verdict == "incertain":
        head = (
            f"Résultat incertain ({pct} %{view_suffix}) : signaux ambigus "
            f"(possible compression forte, retouche locale ou générateur hors distribution)."
        )
        if region_labels:
            spatial = f" Activation modérée relevée vers : {', '.join(region_labels)}."
        else:
            spatial = " Activation faible et diffuse sans foyer net."
    else:
        head = f"Peu d'indices de génération artificielle détectés ({pct} %{view_suffix})."
        spatial = " Aucune zone ne présente d'activation suspecte significative sur la carte d'influence."

    if meta["ai_markers"]:
        meta_txt = f" Métadonnées : marqueurs IA détectés ({', '.join(meta['ai_markers'])})."
    elif meta["has_camera_exif"]:
        cam_name = " ".join(
            x for x in [meta["camera_exif"].get("Make", ""), meta["camera_exif"].get("Model", "")] if x
        ).strip()
        if verdict == "genere":
            meta_txt = (
                f" Métadonnées : profil EXIF caméra présent ({cam_name or 'oui'}) — "
                f"contradiction avec le score visuel (vérification manuelle conseillée)."
            )
        else:
            meta_txt = f" Métadonnées : profil EXIF caméra présent ({cam_name or 'oui'})."
    else:
        meta_txt = (
            " Métadonnées : aucun tag EXIF caméra ni signature C2PA "
            "(fréquent après partage réseau social, non probant seul)."
        )

    fiab_note = " Résolution faible, fiabilité réduite." if fiabilite == "faible" else ""
    return (
        head + spatial + meta_txt
        + f" Résolution source : {orig_size[0]}×{orig_size[1]} px (netteté globale Laplacien={freq['lap_var_global']:.1f})."
        + fiab_note
        + " Estimation probabiliste, pas une preuve absolue."
    )


def analyze(data: bytes, filename: str | None = None) -> dict:
    if not WEIGHTS.exists():
        if image_model_path() is None:
            raise HTTPException(
                503,
                f"Aucun modèle image disponible ({WEIGHTS.name} et {MODEL_PATH.name} absents).",
            )
        suffix = Path(filename or "upload.jpg").suffix.lower() or ".jpg"
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix="df-image-", suffix=suffix, delete=False) as tmp:
                tmp.write(data)
                temp_path = Path(tmp.name)
            return predict_image(temp_path, filename=filename)
        except ImageDecodeError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ImageModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Image illisible ou format non supporté.")

    fiabilite = _fiabilite_image(*img.size)
    meta = _inspect_metadata(img, raw_bytes=data)

    with _lock:
        model, device = _get_model()
        use_gpu = str(device).startswith("cuda")

        x_global = _eval_tf(img).unsqueeze(0).to(device)
        logits_global, heat_rel = _compute_midlayer_gradcam(model, x_global, _target_blocks)
        p_global = _score_calibrated_centered(logits_global)

        if use_gpu:
            w, h = img.size
            side = min(w, h)
            center_sq = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
            x_center = _eval_tf(center_sq).unsqueeze(0).to(device)
            with torch.no_grad():
                logits_center = model(x_center)
            p_center = _score_calibrated_centered(logits_center[0])
            score = float(np.clip(0.55 * p_global + 0.45 * p_center, 0.0, 1.0))
            views = {"global": round(p_global, 4), "center": round(p_center, 4)}
        else:
            score = float(np.clip(p_global, 0.0, 1.0))
            views = {"global": round(p_global, 4)}

        heatmap_method = "Grad-CAM ViT mi-profondeur"

    disp = img.copy()
    if max(disp.size) > 768:
        disp.thumbnail((768, 768), Image.Resampling.LANCZOS)
    disp_u8 = np.asarray(disp, dtype=np.uint8)
    heat_rel_disp = np.clip(
        cv2.resize(heat_rel, disp.size, interpolation=cv2.INTER_CUBIC),
        0.0,
        1.0,
    )

    verdict = verdict_from_score(score)
    if score >= 0.65:
        intensity = 1.0
    elif score >= 0.35:
        intensity = 0.55 + 0.45 * ((score - 0.35) / 0.30)
    else:
        intensity = 0.35 * (score / 0.35)
    heat_disp = np.clip(heat_rel_disp * intensity, 0.0, 1.0)

    overlay_arr = show_cam_on_image(disp_u8.astype(np.float32) / 255.0, heat_disp, use_rgb=True)
    if verdict != "reel":
        contours, region_labels, active_pct, peak = _extract_hot_regions(heat_disp, thr=0.72)
        if contours:
            cv2.drawContours(overlay_arr, contours, -1, (255, 255, 255), 2)
    else:
        contours, region_labels, active_pct, peak = [], [], 0.0, float(heat_disp.max())

    buf = io.BytesIO()
    Image.fromarray(overlay_arr).save(buf, format="PNG")

    freq = _analyze_spatial_forensics(disp_u8)
    explication = _build_explanation(
        score=score,
        fiabilite=fiabilite,
        views=views,
        region_labels=region_labels,
        active_pct=active_pct,
        freq=freq,
        meta=meta,
        orig_size=img.size,
    )

    forensics = {
        "heatmap_method": heatmap_method,
        "views": views,
        "hot_regions": region_labels,
        "active_surface_pct": round(active_pct, 1),
        "peak_activation": round(peak, 2),
        **freq,
        "metadata": meta,
    }

    heatmap_b64 = base64.b64encode(buf.getvalue()).decode()

    return build_response(
        modalite="image",
        score=score,
        fiabilite=fiabilite,
        heatmap=heatmap_b64,
        explication=explication,
        explanation={
            "method": "gradcam",
            "heatmaps": [
                {
                    "image": heatmap_b64,
                    "mime": "image/png",
                    "width": disp.width,
                    "height": disp.height,
                }
            ],
        },
        thresholds={"human": SEUIL_REEL, "ai": SEUIL_GENERE},
        forensics=forensics,
        stub=False,
        width=img.width,
        height=img.height,
        models={"DINOv2-Large-RINE": score},
        device=str(device),
        filename=filename,
    )
