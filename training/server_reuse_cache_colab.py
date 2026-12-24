# ==============================================================================
# MODÈLE 1 (SERVEUR v4) — DINOv2-Large Multi-Couches (RINE) + LoRA + Explicabilité Image & Texte
# ==============================================================================
# Réutilise DIRECTEMENT /content/data_cache_v2 (70 200 images, 0 téléchargement).
# À coller tel quel dans une nouvelle cellule de code en bas de ta session Colab active.
#
# Ce qui le rend nettement supérieur au mobile :
#   1. Backbone DINOv2-Large (304M params, 336x336 = 576 patches) vs ViT-Small (22M, 224x224 = 256 patches)
#   2. Fusion multi-couches style RINE : [CLS] des couches [-9, -5, -1] + PatchAttention spatiale
#      (capte à la fois les artefacts de texture mi-couches et les incohérences sémantiques profondes)
#   3. Gradient Checkpointing activé en train -> batch_size=16 / grad_accum=4 tient largement sur L4/T4
#   4. Régimes symétriques 50% HQ / 30% MQ / 20% LQ (1 seule perturbation légère max en LQ)
#   5. Inférence TTA 2 vues (globale 336x336 + crop central 1:1 336x336), seuil centré sur 0.50
#   6. Explication par IMAGE (heatmap hybride Grad-CAM ViT + PatchAttention + contours zones chaudes)
#   7. Explication par TEXTE :
#        - Niveau 1 (toujours actif, 0 VRAM) : rapport forensique structuré (verdict + accord vues,
#          zones chaudes, bruit résiduel zone chaude vs froide, FFT HF, EXIF/XMP/C2PA)
#        - Niveau 2 (optionnel, enable_vlm_explainer=True) : Qwen2.5-VL-7B-Instruct 4-bit
# ==============================================================================

!pip install -q -U timm grad-cam scikit-learn opencv-python-headless pillow matplotlib scipy pandas

import base64
import copy
import gc
import io
import json
import math
import os
import random
import re
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ExifTags, Image, ImageFilter, ImageOps
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, recall_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

# Montage Drive (no-op si déjà monté)
try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
except Exception:
    pass

# Libération propre de la VRAM éventuellement occupée par un run précédent
for _old_var in ("student", "merged_student", "export_base", "wrapped", "teacher_model", "model", "merged_model", "optimizer"):
    if _old_var in globals():
        del globals()[_old_var]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

assert torch.cuda.is_available(), "Active un runtime GPU dans Colab."
DEVICE = "cuda"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
USE_BF16 = torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
if torch.cuda.get_device_capability(0)[0] >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
print(f"[Server v4 RINE] GPU: {gpu_name} | VRAM: {vram_gb:.1f} Go | AMP dtype: {AMP_DTYPE}")

# ------------------------------------------------------------------------------
# 1. Configuration serveur v4
# ------------------------------------------------------------------------------
SRV_CFG = {
    # Si ton backend FastAPI de prod tourne sur CPU uniquement, bascule sur :
    #   "model_name": "vit_base_patch14_dinov2.lvd142m", "img_size": 224,
    #   "layer_indices": [-5, -3, -1], "lora_last_n_blocks": 8
    "model_name": "vit_large_patch14_dinov2.lvd142m",
    "img_size": 336,
    "layer_indices": [-9, -5, -1],    # fusion multi-couches style RINE (adaptatif si backbone plus court)
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.10,
    "lora_last_n_blocks": 16,
    "head_dropout": 0.15,

    "cache_dir": "/content/data_cache_v2",
    "save_dir": "/content/drive/MyDrive/deepfake_models/server_v3",
    "custom_ood_dir": "/content/drive/MyDrive/deepfake_custom",

    # batch_size=16 / grad_accum=4 (= batch effectif 64) + grad checkpointing -> ~6-7 Go VRAM (0 OOM)
    "epochs": 5,
    "patience": 2,
    "batch_size": 16,
    "grad_accum": 4,
    "num_workers": 4,
    "lr_lora": 1e-4,
    "lr_head": 5e-4,
    "weight_decay": 2e-2,
    "warmup_ratio": 0.08,
    "grad_clip": 1.0,
    "fake_class_weight": 1.0,
    "label_smoothing": 0.05,
    "max_target_fpr": 0.08,

    # Niveau 2 (optionnel) : explication visuelle en langage naturel par Qwen2.5-VL-7B 4-bit
    "enable_vlm_explainer": False,
    "seed": 42,
}

FAKE_CLASS = 0
REAL_CLASS = 1
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

random.seed(SRV_CFG["seed"])
np.random.seed(SRV_CFG["seed"])
torch.manual_seed(SRV_CFG["seed"])
torch.cuda.manual_seed_all(SRV_CFG["seed"])

Path(SRV_CFG["save_dir"]).mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 2. Chargement direct du cache /content/data_cache_v2 (0 téléchargement)
# ------------------------------------------------------------------------------
CACHE_DIR = Path(SRV_CFG["cache_dir"])
MANIFEST_NAMES = {
    "train": CACHE_DIR / "train.csv",
    "val_core": CACHE_DIR / "val_core.csv",
    "val_ood_reddit": CACHE_DIR / "val_ood_reddit.csv",
    "val_faces": CACHE_DIR / "val_faces.csv",
    "test_core": CACHE_DIR / "test_core.csv",
    "test_ood_reddit": CACHE_DIR / "test_ood_reddit.csv",
    "test_faces": CACHE_DIR / "test_faces.csv",
}
missing = [str(p) for p in MANIFEST_NAMES.values() if not p.exists()]
assert not missing, (
    f"Manifestes introuvables dans {CACHE_DIR} : {missing}\n"
    "Vérifie que tu es dans la même session Colab ou extrais data_cache_v2.tar depuis Google Drive."
)

dfs = {k: pd.read_csv(p) for k, p in MANIFEST_NAMES.items()}
train_df = dfs["train"]
val_core_df = dfs["val_core"]
val_reddit_df = dfs["val_ood_reddit"]
val_faces_df = dfs["val_faces"]
val_all_df = pd.concat([val_core_df, val_reddit_df, val_faces_df], ignore_index=True)
test_core_df = dfs["test_core"]
test_reddit_df = dfs["test_ood_reddit"]
test_faces_df = dfs["test_faces"]
test_all_df = pd.concat([test_core_df, test_reddit_df, test_faces_df], ignore_index=True)

# Assertions SHA-256 anti-fuite
train_shas = set(train_df["sha256"].astype(str))
val_shas = set(val_all_df["sha256"].astype(str))
test_shas = set(test_all_df["sha256"].astype(str))
assert len(train_shas & val_shas) == 0, "FUITE train/val détectée !"
assert len(train_shas & test_shas) == 0, "FUITE train/test détectée !"
assert len(val_shas & test_shas) == 0, "FUITE val/test détectée !"
print("Cache /content/data_cache_v2 réutilisé (0 téléchargement) | SHA-256 anti-fuite : PASS")
for name, df_ in dfs.items():
    print(f"  {name:16s}: {len(df_):6d} | fake(0)={int((df_['label']==0).sum())} | real(1)={int((df_['label']==1).sum())}")

CUSTOM_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_custom_rows = []
for _folder, _lbl in [("fake", FAKE_CLASS), ("real", REAL_CLASS)]:
    _d = Path(SRV_CFG["custom_ood_dir"]) / _folder
    if _d.exists():
        for _p in sorted(_d.rglob("*")):
            if _p.is_file() and _p.suffix.lower() in CUSTOM_EXTS:
                _custom_rows.append({
                    "path": str(_p), "label": _lbl, "source": "custom_ood",
                    "generator": _p.parent.name if _p.parent != _d else f"custom_{_folder}",
                    "sha256": "", "orig_w": 0, "orig_h": 0,
                })
custom_ood_df = pd.DataFrame(_custom_rows)

# ------------------------------------------------------------------------------
# 3. Prétraitement symétrique 50% HQ / 30% MQ / 20% LQ & DataLoaders
# ------------------------------------------------------------------------------
_INTERPS = [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]
_TV_INTERPS = [transforms.InterpolationMode.BILINEAR, transforms.InterpolationMode.BICUBIC]


def _reencode_bytes(img: Image.Image, fmt: str, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class QualityBalancedTransform:
    """50% HQ / 30% MQ / 20% LQ identiques sur REAL et FAKE (préserve les micro-artefacts)."""

    def __init__(self, img_size: int):
        self.img_size = img_size
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)
        self.jitter = transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.02)
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(MEAN, STD)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        w, h = img.size
        u = random.random()
        if u < 0.50:
            if random.random() < 0.35:
                img = _reencode_bytes(img, "JPEG", random.randint(92, 99))
        elif u < 0.80:
            if min(w, h) >= 128:
                sc = random.uniform(0.60, 0.90)
                img = img.resize((max(64, int(w * sc)), max(64, int(h * sc))), random.choice(_INTERPS))
            fmt = "JPEG" if random.random() < 0.75 else "WEBP"
            img = _reencode_bytes(img, fmt, random.randint(70, 92))
        else:
            if min(w, h) >= 128:
                sc = random.uniform(0.35, 0.65)
                img = img.resize((max(64, int(w * sc)), max(64, int(h * sc))), random.choice(_INTERPS))
            p_mode = random.random()
            if p_mode < 0.35:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
            elif p_mode < 0.70:
                arr = np.asarray(img, dtype=np.float32)
                arr = np.clip(arr + np.random.normal(0.0, random.uniform(1.5, 6.0), arr.shape), 0, 255).astype(np.uint8)
                img = Image.fromarray(arr)
            img = _reencode_bytes(img, "JPEG", random.randint(40, 70))

        interp = random.choice(_TV_INTERPS)
        if random.random() < 0.5:
            img = transforms.functional.resize(img, (self.img_size, self.img_size), interpolation=interp)
        else:
            img = transforms.RandomResizedCrop(
                self.img_size, scale=(0.75, 1.0), ratio=(0.8, 1.25), interpolation=interp
            )(img)

        return self.norm(self.to_tensor(self.jitter(self.hflip(img))))


class LowQualityEvalAugment:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if min(w, h) >= 128:
            img = img.resize((max(64, w // 2), max(64, h // 2)), Image.Resampling.BILINEAR)
        return _reencode_bytes(img, "JPEG", 40)


IMG_SIZE = SRV_CFG["img_size"]
train_tf = QualityBalancedTransform(IMG_SIZE)
eval_hq_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_lq_tf = transforms.Compose([
    LowQualityEvalAugment(),
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None, return_meta: bool = False):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.sources = df["source"].astype(str).tolist() if "source" in df.columns else ["unknown"] * len(df)
        self.generators = df["generator"].astype(str).tolist() if "generator" in df.columns else ["unknown"] * len(df)
        self.orig_max_dim = (
            np.maximum(df["orig_w"].fillna(0).astype(int), df["orig_h"].fillna(0).astype(int)).tolist()
            if ("orig_w" in df.columns and "orig_h" in df.columns)
            else [0] * len(df)
        )
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        for attempt in range(3):
            cur = (idx + attempt) % len(self.paths)
            try:
                with Image.open(self.paths[cur]) as im:
                    img = ImageOps.exif_transpose(im).convert("RGB")
                if self.transform is not None:
                    img = self.transform(img)
                if self.return_meta:
                    return img, self.labels[cur], self.sources[cur], self.generators[cur], self.orig_max_dim[cur]
                return img, self.labels[cur]
            except Exception:
                continue
        dummy = torch.zeros(3, IMG_SIZE, IMG_SIZE)
        if self.return_meta:
            return dummy, self.labels[idx], self.sources[idx], self.generators[idx], self.orig_max_dim[idx]
        return dummy, self.labels[idx]


def make_loader(df: pd.DataFrame, tf, *, shuffle: bool = False, return_meta: bool = False, drop_last: bool = False):
    nw = SRV_CFG["num_workers"]
    return DataLoader(
        ManifestDataset(df, tf, return_meta=return_meta),
        batch_size=SRV_CFG["batch_size"],
        shuffle=shuffle,
        num_workers=nw,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(nw > 0 and shuffle),
    )


train_dl = make_loader(train_df, train_tf, shuffle=True, drop_last=True)
train_eval_dl = make_loader(train_df.sample(min(1500, len(train_df)), random_state=SRV_CFG["seed"]), eval_hq_tf)
val_core_dl = make_loader(val_core_df, eval_hq_tf)
val_reddit_dl = make_loader(val_reddit_df, eval_hq_tf)
val_faces_dl = make_loader(val_faces_df, eval_hq_tf)
val_all_dl = make_loader(val_all_df, eval_hq_tf)

# ------------------------------------------------------------------------------
# 4. Architecture ServerDeepfakeDetector (Multi-Layer RINE + LoRA + PatchAttentionHead)
# ------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: int = 64, dropout: float = 0.10):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling

    def merge(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            merged.weight.copy_(self.base.weight + delta_w.to(self.base.weight.dtype))
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


class MultiLayerPatchAttentionHead(nn.Module):
    """Agrège les tokens [CLS] de plusieurs couches intermédiaires (RINE) + pooling spatial
    par attention sur les patches de la dernière couche. Retourne (logits, patch_map_2d)."""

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
        patch_toks = self.norm_patch(spatial_last.flatten(2).transpose(1, 2))  # (B, H*W, D)
        attn_w = torch.softmax(self.attn_scorer(patch_toks).squeeze(-1), dim=-1)  # (B, H*W)
        pooled_patch = torch.bmm(attn_w.unsqueeze(1), patch_toks).squeeze(1)      # (B, D)
        feat = torch.cat(cls_feats + [pooled_patch], dim=-1)
        logits = self.classifier(feat)
        return logits, attn_w.view(b, h, w)


class ServerDeepfakeDetector(nn.Module):
    def __init__(
        self,
        model_name: str,
        img_size: int = 336,
        layer_indices: list[int] | None = None,
        num_classes: int = 2,
        dropout: float = 0.15,
        pretrained: bool = True,
        lora_r: int = 0,
        lora_alpha: int = 64,
        lora_dropout: float = 0.10,
        lora_last_n_blocks: int = 16,
    ):
        super().__init__()
        self.model_name = model_name
        self.img_size = img_size
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, img_size=img_size)
        n_blocks = len(self.backbone.blocks)
        if layer_indices is None:
            self.layer_indices = [-9, -5, -1] if n_blocks >= 20 else [-5, -3, -1]
        else:
            self.layer_indices = [i for i in layer_indices if -n_blocks <= i < n_blocks]
            if not self.layer_indices:
                self.layer_indices = [-1]
        self.embed_dim = self.backbone.num_features
        self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 1)
        self.head = MultiLayerPatchAttentionHead(
            self.embed_dim,
            num_layers=len(self.layer_indices),
            num_classes=num_classes,
            dropout=dropout,
        )
        if lora_r > 0:
            self.apply_lora(lora_r, lora_alpha, lora_dropout, lora_last_n_blocks)

    def apply_lora(self, r: int, alpha: int, dropout: float, last_n_blocks: int):
        for p in self.backbone.parameters():
            p.requires_grad = False
        blocks = self.backbone.blocks
        start = max(0, len(blocks) - last_n_blocks)
        for blk in blocks[start:]:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, r=r, alpha=alpha, dropout=dropout)
            blk.attn.proj = LoRALinear(blk.attn.proj, r=r, alpha=alpha, dropout=dropout)
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def merge_lora(self):
        for blk in self.backbone.blocks:
            if isinstance(blk.attn.qkv, LoRALinear):
                blk.attn.qkv = blk.attn.qkv.merge()
            if isinstance(blk.attn.proj, LoRALinear):
                blk.attn.proj = blk.attn.proj.merge()
        return self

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


model = ServerDeepfakeDetector(
    model_name=SRV_CFG["model_name"],
    img_size=SRV_CFG["img_size"],
    layer_indices=SRV_CFG["layer_indices"],
    num_classes=2,
    dropout=SRV_CFG["head_dropout"],
    pretrained=True,
    lora_r=SRV_CFG["lora_r"],
    lora_alpha=SRV_CFG["lora_alpha"],
    lora_dropout=SRV_CFG["lora_dropout"],
    lora_last_n_blocks=SRV_CFG["lora_last_n_blocks"],
).to(DEVICE)

n_tot = sum(p.numel() for p in model.parameters())
n_trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(
    f"layer_indices={model.layer_indices} | num_prefix_tokens={model.num_prefix_tokens} | "
    f"totaux={n_tot/1e6:.2f}M | entraînables={n_trn/1e6:.2f}M ({100*n_trn/n_tot:.2f}%)"
)

# ------------------------------------------------------------------------------
# 5. Entraînement (grad checkpointing anti-OOM) + Early Stopping OOD composite
# ------------------------------------------------------------------------------
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor([SRV_CFG["fake_class_weight"], 1.0], device=DEVICE),
    label_smoothing=SRV_CFG["label_smoothing"],
)
lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "head." not in n]
head_params = [p for n, p in model.named_parameters() if p.requires_grad and "head." in n]

optimizer = torch.optim.AdamW(
    [
        {"params": lora_params, "lr": SRV_CFG["lr_lora"]},
        {"params": head_params, "lr": SRV_CFG["lr_head"]},
    ],
    weight_decay=SRV_CFG["weight_decay"],
)

steps_per_epoch = max(1, math.ceil(len(train_dl) / SRV_CFG["grad_accum"]))
total_steps = steps_per_epoch * SRV_CFG["epochs"]
warmup_steps = max(1, int(total_steps * SRV_CFG["warmup_ratio"]))
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
)
scaler = torch.amp.GradScaler("cuda", enabled=(not USE_BF16))


@torch.no_grad()
def evaluate_logits(mdl, loader, return_meta: bool = False):
    mdl.eval()
    if hasattr(mdl.backbone, "set_grad_checkpointing"):
        mdl.backbone.set_grad_checkpointing(False)
    lgs, lbs, srcs, gens, dims = [], [], [], [], []
    for batch in loader:
        if return_meta:
            x, y, s, g, d = batch
            srcs.extend(s)
            gens.extend(g)
            dims.extend(d.tolist() if torch.is_tensor(d) else list(d))
        else:
            x, y = batch
        x = x.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            out = mdl(x)
        lgs.append(out.float().cpu())
        lbs.append(y.cpu())
    if return_meta:
        return torch.cat(lgs), torch.cat(lbs).numpy(), srcs, gens, np.array(dims)
    return torch.cat(lgs), torch.cat(lbs).numpy()


def compute_metrics(probs_fake: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    yt = (labels == FAKE_CLASS).astype(int)
    yp = (probs_fake >= threshold).astype(int)
    auc = roc_auc_score(yt, probs_fake) if len(np.unique(yt)) > 1 else float("nan")
    rec = recall_score(yt, yp, zero_division=0)
    f1 = f1_score(yt, yp, zero_division=0)
    n_real = max(1, (yt == 0).sum())
    fpr = ((yp == 1) & (yt == 0)).sum() / n_real
    return dict(acc=float((yp == yt).mean()), auc=float(auc), f1=float(f1), recall_fake=float(rec), fpr_real=float(fpr))


best_ckpt_path = Path(SRV_CFG["save_dir"]) / "server_v4_rine_lora_best.pt"
best_composite = -1.0
epochs_no_improve = 0

for epoch in range(1, SRV_CFG["epochs"] + 1):
    model.train()
    if hasattr(model.backbone, "set_grad_checkpointing"):
        model.backbone.set_grad_checkpointing(True)
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(train_dl, desc=f"[Server v4 RINE] Epoch {epoch}/{SRV_CFG['epochs']}")

    for step_idx, (x, y) in enumerate(pbar, start=1):
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            loss = criterion(model(x), y) / SRV_CFG["grad_accum"]

        if USE_BF16:
            loss.backward()
        else:
            scaler.scale(loss).backward()

        running_loss += loss.item() * SRV_CFG["grad_accum"]

        if step_idx % SRV_CFG["grad_accum"] == 0 or step_idx == len(train_dl):
            if USE_BF16:
                torch.nn.utils.clip_grad_norm_(model.parameters(), SRV_CFG["grad_clip"])
                optimizer.step()
            else:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), SRV_CFG["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        pbar.set_postfix(loss=f"{running_loss / step_idx:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    lg_tr, lb_tr = evaluate_logits(model, train_eval_dl)
    auc_tr = compute_metrics(torch.softmax(lg_tr, 1)[:, FAKE_CLASS].numpy(), lb_tr)["auc"]
    lg_c, lb_c = evaluate_logits(model, val_core_dl)
    lg_r, lb_r = evaluate_logits(model, val_reddit_dl)
    lg_f, lb_f = evaluate_logits(model, val_faces_dl)

    mc = compute_metrics(torch.softmax(lg_c, 1)[:, FAKE_CLASS].numpy(), lb_c)
    mr = compute_metrics(torch.softmax(lg_r, 1)[:, FAKE_CLASS].numpy(), lb_r)
    mf = compute_metrics(torch.softmax(lg_f, 1)[:, FAKE_CLASS].numpy(), lb_f)
    composite = 0.4 * mc["auc"] + 0.4 * mr["auc"] + 0.2 * mf["auc"]

    print(
        f"[Epoch {epoch}] loss={running_loss/len(train_dl):.4f} | composite_val_auc={composite:.4f} | "
        f"train_auc={auc_tr:.4f} | val_core={mc['auc']:.4f} | val_reddit={mr['auc']:.4f} (FPR={mr['fpr_real']:.3f}) | "
        f"val_faces={mf['auc']:.4f} | gap(tr-reddit)={auc_tr-mr['auc']:+.4f}"
    )

    if composite > best_composite:
        best_composite = composite
        epochs_no_improve = 0
        torch.save({
            "version": "v4_rine_multilayer",
            "model_name": SRV_CFG["model_name"],
            "img_size": SRV_CFG["img_size"],
            "layer_indices": model.layer_indices,
            "head_dropout": SRV_CFG["head_dropout"],
            "state_dict": model.state_dict(),
            "composite_val_auc": composite,
            "val_breakdown": {"core": mc, "reddit": mr, "faces": mf},
            "classes": {"fake": FAKE_CLASS, "real": REAL_CLASS},
        }, best_ckpt_path)
        print(f"  -> Nouveau meilleur checkpoint sauvegardé (composite={composite:.4f})")
    else:
        epochs_no_improve += 1
        print(f"  -> Pas d'amélioration OOD ({epochs_no_improve}/{SRV_CFG['patience']})")
        if epochs_no_improve >= SRV_CFG["patience"]:
            print("Early stopping déclenché.")
            break

# ------------------------------------------------------------------------------
# 6. Calibration Température + Seuil FPR<=8% (centré sur 0.50) + 6 Benchmarks + Export fusionné
# ------------------------------------------------------------------------------
ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["state_dict"])
model.to(DEVICE).eval()
if hasattr(model.backbone, "set_grad_checkpointing"):
    model.backbone.set_grad_checkpointing(False)


def fit_temperature(logits: torch.Tensor, labels: np.ndarray) -> float:
    logits_d = logits.to(DEVICE)
    labels_d = torch.tensor(labels, dtype=torch.long, device=DEVICE)
    log_temp = nn.Parameter(torch.zeros(1, device=DEVICE))
    opt = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits_d / log_temp.exp().clamp(0.2, 5.0), labels_d)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_temp.exp().clamp(0.2, 5.0).item())


def find_balanced_threshold(probs_fake: np.ndarray, labels: np.ndarray, max_fpr: float = 0.08) -> float:
    yt = (labels == FAKE_CLASS).astype(int)
    fpr, tpr, thresholds = roc_curve(yt, probs_fake)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.5
    best_idx = valid[int(np.argmax(tpr[valid] - fpr[valid]))]
    return float(np.clip(thresholds[best_idx], 0.10, 0.90))


val_logits, val_labels = evaluate_logits(model, val_all_dl)
TEMPERATURE = fit_temperature(val_logits, val_labels)
val_probs = torch.softmax(val_logits / TEMPERATURE, dim=1)[:, FAKE_CLASS].numpy()
THRESHOLD = find_balanced_threshold(val_probs, val_labels, max_fpr=SRV_CFG["max_target_fpr"])
LOGIT_SHIFT = math.log(THRESHOLD / (1.0 - THRESHOLD))
print(f"\nTEMPERATURE={TEMPERATURE:.4f} | THRESHOLD={THRESHOLD:.4f} (FPR <= {SRV_CFG['max_target_fpr']:.0%}) | LOGIT_SHIFT={LOGIT_SHIFT:+.4f}")

bench_rows = []
hires_reals_probs = []
for bname, df_b in [("test_core", test_core_df), ("test_ood_reddit", test_reddit_df), ("test_faces", test_faces_df)]:
    for qname, tf_q in [("HQ", eval_hq_tf), ("LQ", eval_lq_tf)]:
        dl_b = make_loader(df_b, tf_q, return_meta=True)
        lg_b, lb_b, _, _, dims_b = evaluate_logits(model, dl_b, return_meta=True)
        pr_b = torch.softmax(lg_b / TEMPERATURE, dim=1)[:, FAKE_CLASS].numpy()
        mb = compute_metrics(pr_b, lb_b, threshold=THRESHOLD)
        bench_rows.append({
            "dataset": bname, "regime": qname, "n": len(df_b),
            "AUC": round(mb["auc"], 4),
            "Recall_FAKE": round(mb["recall_fake"], 4),
            "FPR_REAL": round(mb["fpr_real"], 4),
            "Acc": round(mb["acc"], 4),
        })
        if qname == "HQ":
            mask_hr = (lb_b == REAL_CLASS) & (dims_b >= 1000)
            if mask_hr.any():
                hires_reals_probs.extend(pr_b[mask_hr].tolist())

print("\n=== BENCHMARKS SERVEUR v4 RINE JAMAIS VUS (au seuil calibré) ===")
print(pd.DataFrame(bench_rows).to_string(index=False))

if hires_reals_probs:
    hr = np.array(hires_reals_probs)
    print(f"\nVraies photos haute résolution (>=1000 px) : n={len(hr)} | mean P(fake)={hr.mean():.4f} | FPR={float((hr >= THRESHOLD).mean()):.2%}")

if len(custom_ood_df) > 0:
    ood_dl = make_loader(custom_ood_df, eval_hq_tf, return_meta=True)
    lg_o, lb_o, _, _, _ = evaluate_logits(model, ood_dl, return_meta=True)
    pr_o = torch.softmax(lg_o / TEMPERATURE, dim=1)[:, FAKE_CLASS].numpy()
    print("\n=== CUSTOM OOD (Drive/deepfake_custom) ===")
    print(compute_metrics(pr_o, lb_o, threshold=THRESHOLD))

# Export fusionné (nn.Linear standards, zéro LoRA) compatible backend + distillation Mobile v4
merged_model = copy.deepcopy(model).cpu().merge_lora().eval()
merged_path = Path(SRV_CFG["save_dir"]) / "server_dinov2_l_merged.pt"
torch.save({
    "version": "v4_rine_multilayer",
    "model_name": SRV_CFG["model_name"],
    "img_size": SRV_CFG["img_size"],
    "layer_indices": model.layer_indices,
    "head_dropout": SRV_CFG["head_dropout"],
    "state_dict": merged_model.state_dict(),
    "temperature": TEMPERATURE,
    "threshold": THRESHOLD,
    "logit_shift": LOGIT_SHIFT,
    "classes": {"fake": FAKE_CLASS, "real": REAL_CLASS},
    "benchmarks_hq_lq": bench_rows,
}, merged_path)
print(f"\nModèle serveur fusionné sauvegardé : {merged_path} ({merged_path.stat().st_size/1e6:.1f} Mo)")

# ------------------------------------------------------------------------------
# 7. Explicabilité complète par IMAGE (Heatmap hybride + contours) & TEXTE (Forensique + EXIF/C2PA + VLM optionnel)
# ------------------------------------------------------------------------------
class VitReshapeTransform:
    def __init__(self, num_prefix_tokens: int):
        self.num_prefix_tokens = num_prefix_tokens

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        patches = tensor[:, self.num_prefix_tokens:, :]
        b, n, d = patches.shape
        side = int(math.isqrt(n))
        return patches.reshape(b, side, side, d).permute(0, 3, 1, 2).contiguous()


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


def inspect_metadata(pil_img: Image.Image, raw_bytes: bytes | None = None) -> dict:
    """Inspecte EXIF + XMP/C2PA dans les octets bruts (si fournis)."""
    exif_camera = {}
    try:
        exif = pil_img.getexif()
        if exif:
            for tag_id, val in exif.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if name in ("Make", "Model", "LensModel", "DateTimeOriginal", "FNumber", "ExposureTime", "ISOSpeedRatings", "Software"):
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


def analyze_spatial_forensics(disp_rgb_uint8: np.ndarray, heat_disp: np.ndarray) -> dict:
    """Compare le bruit haute fréquence (résidu Laplacien) dans les zones chaudes vs froides + FFT HF."""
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

    hot_mask = heat_disp >= 0.65
    cold_mask = heat_disp < 0.35
    hot_var = float(lap[hot_mask].var()) if hot_mask.sum() >= 64 else lap_var_global
    cold_var = float(lap[cold_mask].var()) if cold_mask.sum() >= 64 else lap_var_global

    return {
        "fft_hf_ratio": round(hf_ratio, 3),
        "lap_var_global": round(lap_var_global, 2),
        "lap_var_hot": round(hot_var, 2),
        "lap_var_cold": round(cold_var, 2),
        "hot_cold_ratio": round(hot_var / max(1e-3, cold_var), 2),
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


def _score_calibrated_centered(logits: torch.Tensor, temperature: float, logit_shift: float) -> float:
    scaled = logits.float() / max(temperature, 1e-4)
    shifted = scaled + torch.tensor([-0.5 * logit_shift, 0.5 * logit_shift], device=scaled.device, dtype=scaled.dtype)
    return float(torch.softmax(shifted, dim=-1)[FAKE_CLASS].item())


def _make_tta_batch(img: Image.Image) -> torch.Tensor:
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    center_sq = img.crop((left, top, left + side, top + side))
    return torch.stack([eval_hq_tf(img), eval_hq_tf(center_sq)], dim=0)


def _verdict_3bands(score: float) -> str:
    # Aligné sur backend/models/fusion.py (0.35 / 0.65)
    if score < 0.35:
        return "reel"
    if score < 0.65:
        return "incertain"
    return "genere"


def _build_structured_explanation(
    score: float,
    verdict: str,
    p_global: float,
    p_center: float,
    region_labels: list[str],
    active_pct: float,
    peak: float,
    freq: dict,
    meta: dict,
    orig_size: tuple[int, int],
) -> str:
    pct = round(score * 100)
    verdict_fr = {"genere": "Probablement généré", "incertain": "Incertain", "reel": "Probablement réel"}[verdict]

    lines = [
        f"Verdict : {verdict_fr} ({pct} % — global {round(p_global*100)} % / zoom central {round(p_center*100)} %)."
    ]
    if abs(p_global - p_center) > 0.25:
        lines.append("Attention : fort écart entre la vue globale et le zoom central (possible édition locale ou recadrage).")

    if region_labels:
        lines.append(
            f"Zones les plus influentes entourées sur la heatmap : {', '.join(region_labels)} "
            f"({active_pct:.1f} % de surface fortement activée, pic={peak:.2f})."
        )
    else:
        lines.append(
            f"Activation diffuse sans foyer isolé ({active_pct:.1f} % de surface >= 0.65, pic={peak:.2f})."
        )

    ratio = freq["hot_cold_ratio"]
    if ratio < 0.70:
        tex_diag = "micro-texture nettement plus lissée dans la zone chaude que dans le reste de l'image"
    elif ratio > 1.45:
        tex_diag = "bruit/hautes fréquences anormalement concentrés dans la zone chaude"
    else:
        tex_diag = "niveau de bruit résiduel cohérent entre zone chaude et reste de l'image"
    lines.append(
        f"Indices fréquentiels : {tex_diag} (ratio chaud/froid={ratio:.2f}, Laplacien global={freq['lap_var_global']:.1f}, FFT HF={freq['fft_hf_ratio']:.2f})."
    )

    if meta["ai_markers"]:
        lines.append(f"Métadonnées : marqueurs IA détectés ({', '.join(meta['ai_markers'])}).")
    elif meta["has_camera_exif"]:
        cam_name = " ".join(x for x in [meta["camera_exif"].get("Make", ""), meta["camera_exif"].get("Model", "")] if x).strip()
        lines.append(f"Métadonnées : profil EXIF caméra présent ({cam_name or 'oui'}, falsifiable mais cohérent).")
    else:
        lines.append("Métadonnées : aucun tag EXIF caméra ni signature C2PA (fréquent après partage réseau social).")

    lines.append(f"Résolution source : {orig_size[0]}×{orig_size[1]} px. Estimation probabiliste, pas une preuve absolue.")
    return " ".join(lines)


def analyze_server_image(pil_img: Image.Image, raw_bytes: bytes | None = None) -> dict:
    if hasattr(model.backbone, "set_grad_checkpointing"):
        model.backbone.set_grad_checkpointing(False)
    model.eval()

    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    meta = inspect_metadata(img, raw_bytes)

    # TTA 2 vues (globale + zoom central carré 1:1)
    batch_x = _make_tta_batch(img).to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        logits_tta, patch_maps = model.forward_with_map(batch_x)

    p_global = _score_calibrated_centered(logits_tta[0], TEMPERATURE, LOGIT_SHIFT)
    p_center = _score_calibrated_centered(logits_tta[1], TEMPERATURE, LOGIT_SHIFT)
    score = float(np.clip(0.55 * p_global + 0.45 * p_center, 0.0, 1.0))
    verdict = _verdict_3bands(score)
    pm = patch_maps[0].float().cpu().numpy()

    # Heatmap hybride Grad-CAM ViT (fp32 pour gradients propres) + PatchAttention
    x_cam = batch_x[0:1].float()
    with GradCAM(
        model=model,
        target_layers=[model.backbone.blocks[-1].norm1],
        reshape_transform=VitReshapeTransform(model.num_prefix_tokens),
    ) as cam:
        gc_map = cam(input_tensor=x_cam, targets=[ClassifierOutputTarget(FAKE_CLASS)])[0]

    pm_up = cv2.resize(pm.astype(np.float32), (model.img_size, model.img_size), interpolation=cv2.INTER_CUBIC)
    pm_up = (pm_up - pm_up.min()) / max(1e-8, pm_up.max() - pm_up.min())
    gc_up = (gc_map - gc_map.min()) / max(1e-8, gc_map.max() - gc_map.min())
    hybrid = np.clip(0.6 * gc_up + 0.4 * pm_up, 0.0, 1.0)

    disp = img.copy()
    if max(disp.size) > 768:
        disp.thumbnail((768, 768), Image.Resampling.LANCZOS)
    disp_u8 = np.asarray(disp, dtype=np.uint8)
    heat_disp = cv2.resize(hybrid, disp.size, interpolation=cv2.INTER_CUBIC)

    # Overlay + contours nets des foyers chauds (explication par IMAGE)
    overlay_arr = show_cam_on_image(disp_u8.astype(np.float32) / 255.0, heat_disp, use_rgb=True)
    contours, region_labels, active_pct, peak = _extract_hot_regions(heat_disp, thr=0.72)
    if contours:
        cv2.drawContours(overlay_arr, contours, -1, (255, 255, 255), 2)
    overlay_pil = Image.fromarray(overlay_arr)

    freq = analyze_spatial_forensics(disp_u8, heat_disp)
    explication = _build_structured_explanation(
        score, verdict, p_global, p_center, region_labels, active_pct, peak, freq, meta, img.size
    )

    buf = io.BytesIO()
    overlay_pil.save(buf, format="PNG")
    return {
        "modalite": "image",
        "score": round(score, 4),
        "verdict": verdict,
        "heatmap": base64.b64encode(buf.getvalue()).decode(),
        "explication": explication,
        "forensics": {"views": {"global": round(p_global, 4), "center": round(p_center, 4)}, **freq, "metadata": meta},
        "_overlay_pil": overlay_pil,
    }


# Démonstration visuelle sur 4 images test_ood_reddit jamais vues
sample_rows = test_reddit_df.sample(min(4, len(test_reddit_df)), random_state=7)
fig, axes = plt.subplots(1, len(sample_rows), figsize=(18, 5))
if len(sample_rows) == 1:
    axes = [axes]
for ax, (_, row) in zip(axes, sample_rows.iterrows()):
    raw_b = Path(row["path"]).read_bytes()
    res = analyze_server_image(Image.open(io.BytesIO(raw_b)), raw_bytes=raw_b)
    ax.imshow(res["_overlay_pil"])
    ax.axis("off")
    gt = "FAKE" if row["label"] == FAKE_CLASS else "REAL"
    ax.set_title(f"GT={gt} ({row['generator'][:16]})\nP(fake)={res['score']:.2f} [{res['verdict']}]", fontsize=9)
    print(f"[{gt}] {res['explication']}\n")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------------------
# 8. (OPTIONNEL) Niveau 2 Texte : Explication visuelle par VLM (Qwen2.5-VL-7B 4-bit)
# ------------------------------------------------------------------------------
if SRV_CFG["enable_vlm_explainer"]:
    !pip install -q -U transformers accelerate bitsandbytes qwen-vl-utils
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    VLM_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=AMP_DTYPE,
        bnb_4bit_use_double_quant=True,
    )
    vlm_processor = AutoProcessor.from_pretrained(VLM_ID)
    vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(VLM_ID, quantization_config=bnb_cfg, device_map="auto").eval()

    @torch.no_grad()
    def explain_with_vlm(pil_img: Image.Image, overlay_pil: Image.Image, report_txt: str) -> str:
        prompt = (
            f"Tu es un analyste forensique d'images. Voici le rapport du détecteur calibré :\n{report_txt}\n\n"
            "Tu vois l'image originale puis la carte de chaleur (zones entourées en blanc = foyers les plus influents). "
            "Décris en français, en 3 à 5 phrases factuelles et concises, les anomalies visuelles concrètes visibles "
            "(textures de peau, reflets, ombres, géométrie, mains, yeux, texte, arrière-plan) dans les zones entourées. "
            "Ne contredis pas le score du classifieur et n'affirme aucune certitude absolue."
        )
        messages = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "image", "image": overlay_pil}, {"type": "text", "text": prompt}]}]
        text = vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = vlm_processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(vlm_model.device)
        out_ids = vlm_model.generate(**inputs, max_new_tokens=220, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
        return vlm_processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    _demo_b = Path(test_reddit_df.iloc[0]["path"]).read_bytes()
    _demo_im = Image.open(io.BytesIO(_demo_b)).convert("RGB")
    _demo_res = analyze_server_image(_demo_im, raw_bytes=_demo_b)
    print("\n=== Explication VLM (Niveau 2) ===")
    print(explain_with_vlm(_demo_im, _demo_res["_overlay_pil"], _demo_res["explication"]))
else:
    print("enable_vlm_explainer=False -> Niveau 1 forensique/EXIF-C2PA actif (0 VRAM supplémentaire).")
