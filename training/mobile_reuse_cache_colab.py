# ==============================================================================
# MODÈLE 2 (MOBILE v4 ONNX) — Script autonome 1 cellule réutilisant /content/data_cache_v2
# ==============================================================================
# Corrige le sous-apprentissage mesuré sur mobile_v3 (AUC core=0.764, INT8=-3.7 pts, FPR<=5% trop dur) :
#   1. Capacité LoRA relevée : r=16, alpha=32, 12/12 blocs (~2.4M params entraînables, toujours gelé)
#   2. Régimes symétriques moins destructifs : 50% HQ / 30% MQ / 20% LQ (1 seule perturbation légère max)
#   3. Seuil équilibré : FPR(REAL) <= 8% (centré directement sur P(fake)=0.50 dans l'ONNX)
#   4. Distillation AUTO si server_v3/server_dinov2_l_merged.pt est présent sur Drive
#   5. INT8 dynamique excluant Conv (patch_embed.proj) ET la tête finale (head) pour limiter la perte AUC
#   6. Sauvegarde dans /content/drive/MyDrive/deepfake_models/mobile_v4 (ne touche pas à mobile_v3)
# ==============================================================================

!pip install -q -U timm scikit-learn onnx onnxruntime onnxscript pillow pandas

import copy
import gc
import io
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image, ImageFilter, ImageOps
from sklearn.metrics import f1_score, recall_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
except Exception:
    pass

# Libération propre de la VRAM avant démarrage
for _old_var in ("model", "merged_model", "student", "merged_student", "export_base", "wrapped", "teacher_model", "optimizer"):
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
print(f"[Mobile v4] GPU: {gpu_name} | VRAM: {vram_gb:.1f} Go | AMP dtype: {AMP_DTYPE}")

# ------------------------------------------------------------------------------
# 1. Configuration Mobile v4 (anti-underfitting + anti-overfitting)
# ------------------------------------------------------------------------------
MOB_CFG = {
    "student_backbone": "vit_small_patch14_dinov2.lvd142m",
    "img_size": 224,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.10,
    "lora_last_n_blocks": 12,     # les 12 blocs du ViT-S adaptés par LoRA (~2.4M params)
    "head_dropout": 0.15,

    # Distillation AUTO depuis le serveur v3 s'il existe sur Drive
    "use_teacher_distillation": True,
    "teacher_ckpt": "/content/drive/MyDrive/deepfake_models/server_v3/server_dinov2_l_merged.pt",
    "kd_alpha": 0.45,
    "kd_temp": 2.0,

    "cache_dir": "/content/data_cache_v2",
    "save_dir": "/content/drive/MyDrive/deepfake_models/mobile_v4",
    "custom_ood_dir": "/content/drive/MyDrive/deepfake_custom",

    "epochs": 6,
    "patience": 2,
    "batch_size": 64,
    "num_workers": 4,
    "lr_lora": 1.5e-4,
    "lr_head": 5e-4,
    "weight_decay": 2e-2,
    "warmup_ratio": 0.08,
    "grad_clip": 1.0,
    "fake_class_weight": 1.0,
    "label_smoothing": 0.05,
    "max_target_fpr": 0.08,
    "seed": 42,
}

FAKE_CLASS = 0
REAL_CLASS = 1
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

random.seed(MOB_CFG["seed"])
np.random.seed(MOB_CFG["seed"])
torch.manual_seed(MOB_CFG["seed"])
torch.cuda.manual_seed_all(MOB_CFG["seed"])

if vram_gb < 18 and MOB_CFG["batch_size"] > 32:
    print(f"VRAM {vram_gb:.1f} Go : ajustement batch_size=32")
    MOB_CFG["batch_size"] = 32

Path(MOB_CFG["save_dir"]).mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 2. Chargement direct du cache /content/data_cache_v2 (0 téléchargement)
# ------------------------------------------------------------------------------
CACHE_DIR = Path(MOB_CFG["cache_dir"])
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
assert not missing, f"Manifestes introuvables dans {CACHE_DIR} : {missing}"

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

train_shas = set(train_df["sha256"].astype(str))
val_shas = set(val_all_df["sha256"].astype(str))
test_shas = set(test_all_df["sha256"].astype(str))
assert len(train_shas & val_shas) == 0, "FUITE train/val détectée !"
assert len(train_shas & test_shas) == 0, "FUITE train/test détectée !"
assert len(val_shas & test_shas) == 0, "FUITE val/test détectée !"
print("Cache /content/data_cache_v2 réutilisé (0 téléchargement) | SHA-256 anti-fuite : PASS")

CUSTOM_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_custom_rows = []
for _folder, _lbl in [("fake", FAKE_CLASS), ("real", REAL_CLASS)]:
    _d = Path(MOB_CFG["custom_ood_dir"]) / _folder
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


IMG_SIZE = MOB_CFG["img_size"]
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
    nw = MOB_CFG["num_workers"]
    return DataLoader(
        ManifestDataset(df, tf, return_meta=return_meta),
        batch_size=MOB_CFG["batch_size"],
        shuffle=shuffle,
        num_workers=nw,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(nw > 0 and shuffle),
    )


# ------------------------------------------------------------------------------
# 4. Architecture MobileDeepfakeDetector (LoRA r=16 sur 12/12 blocs) + Teacher optionnel
# ------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.10):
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


def _is_vit_family(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("vit", "eva", "swin", "deit", "dinov2"))


class MobileDeepfakeDetector(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        img_size: int = 224,
        pretrained: bool = True,
        head_dropout: float = 0.15,
        lora_r: int = 0,
        lora_alpha: int = 32,
        lora_dropout: float = 0.10,
        lora_last_n_blocks: int = 12,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.is_vit = _is_vit_family(backbone_name)
        extra = {"img_size": img_size} if self.is_vit else {}
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, **extra)
        dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(head_dropout),
            nn.Linear(dim, 2),
        )
        if lora_r > 0:
            self._apply_adaptation(lora_r, lora_alpha, lora_dropout, lora_last_n_blocks)

    def _apply_adaptation(self, r: int, alpha: int, dropout: float, last_n_blocks: int):
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.is_vit and hasattr(self.backbone, "blocks"):
            blocks = self.backbone.blocks
            start = max(0, len(blocks) - last_n_blocks)
            for blk in blocks[start:]:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, r=r, alpha=alpha, dropout=dropout)
                blk.attn.proj = LoRALinear(blk.attn.proj, r=r, alpha=alpha, dropout=dropout)
            if hasattr(self.backbone, "norm"):
                for p in self.backbone.norm.parameters():
                    p.requires_grad = True
        elif hasattr(self.backbone, "stages"):
            for p in self.backbone.stages[-1].parameters():
                p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def merge_lora(self):
        if self.is_vit and hasattr(self.backbone, "blocks"):
            for blk in self.backbone.blocks:
                if isinstance(blk.attn.qkv, LoRALinear):
                    blk.attn.qkv = blk.attn.qkv.merge()
                if isinstance(blk.attn.proj, LoRALinear):
                    blk.attn.proj = blk.attn.proj.merge()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


teacher_model = None
TEACHER_IMG_SIZE = IMG_SIZE
KD_ACTIVE = False
if MOB_CFG["use_teacher_distillation"] and Path(MOB_CFG["teacher_ckpt"]).exists():
    t_ckpt = torch.load(MOB_CFG["teacher_ckpt"], map_location="cpu", weights_only=False)
    TEACHER_IMG_SIZE = int(t_ckpt.get("img_size", 336))
    t_layer_indices = t_ckpt.get("layer_indices")
    t_dropout = float(t_ckpt.get("head_dropout", 0.15))

    if t_layer_indices is not None:
        # Format v4 RINE multi-couches
        class _TeacherMultiLayerHead(nn.Module):
            def __init__(self, embed_dim: int, num_layers: int, num_classes: int = 2, dropout: float = 0.15):
                super().__init__()
                self.cls_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
                self.norm_patch = nn.LayerNorm(embed_dim)
                self.attn_scorer = nn.Sequential(nn.Linear(embed_dim, embed_dim // 4), nn.GELU(), nn.Linear(embed_dim // 4, 1))
                in_dim = embed_dim * (num_layers + 1)
                self.classifier = nn.Sequential(
                    nn.LayerNorm(in_dim), nn.Dropout(dropout), nn.Linear(in_dim, embed_dim),
                    nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(embed_dim, num_classes),
                )

            def forward(self, cls_list, spatial_last):
                cls_feats = [n(c) for n, c in zip(self.cls_norms, cls_list)]
                p = self.norm_patch(spatial_last.flatten(2).transpose(1, 2))
                w = torch.softmax(self.attn_scorer(p).squeeze(-1), dim=-1)
                pooled = torch.bmm(w.unsqueeze(1), p).squeeze(1)
                return self.classifier(torch.cat(cls_feats + [pooled], dim=-1))

        class _TeacherModel(nn.Module):
            def __init__(self, model_name: str, img_size: int, layer_indices: list[int], head_dropout: float):
                super().__init__()
                self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0, img_size=img_size)
                self.layer_indices = layer_indices
                self.head = _TeacherMultiLayerHead(self.backbone.num_features, len(layer_indices), 2, head_dropout)

            def forward(self, x):
                _, inters = self.backbone.forward_intermediates(x, indices=self.layer_indices, return_prefix_tokens=True, norm=True)
                return self.head([pref[:, 0] for (_, pref) in inters], inters[-1][0])

        teacher_model = _TeacherModel(t_ckpt["model_name"], TEACHER_IMG_SIZE, t_layer_indices, t_dropout)
    else:
        # Format v3 monocouche
        class _TeacherPatchHead(nn.Module):
            def __init__(self, embed_dim: int, num_classes: int = 2, dropout: float = 0.15):
                super().__init__()
                self.norm_cls = nn.LayerNorm(embed_dim)
                self.norm_patch = nn.LayerNorm(embed_dim)
                self.attn_scorer = nn.Sequential(nn.Linear(embed_dim, embed_dim // 4), nn.GELU(), nn.Linear(embed_dim // 4, 1))
                self.classifier = nn.Sequential(
                    nn.LayerNorm(embed_dim * 2), nn.Dropout(dropout), nn.Linear(embed_dim * 2, embed_dim // 2),
                    nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(embed_dim // 2, num_classes),
                )

            def forward(self, cls_tok, patch_toks):
                c = self.norm_cls(cls_tok)
                p = self.norm_patch(patch_toks)
                w = torch.softmax(self.attn_scorer(p).squeeze(-1), dim=-1)
                return self.classifier(torch.cat([c, torch.bmm(w.unsqueeze(1), p).squeeze(1)], dim=-1))

        class _TeacherModel(nn.Module):
            def __init__(self, model_name: str, img_size: int, head_dropout: float):
                super().__init__()
                self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0, img_size=img_size)
                self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 1)
                self.head = _TeacherPatchHead(self.backbone.num_features, 2, head_dropout)

            def forward(self, x):
                toks = self.backbone.forward_features(x)
                return self.head(toks[:, 0], toks[:, self.num_prefix_tokens:])

        teacher_model = _TeacherModel(t_ckpt["model_name"], TEACHER_IMG_SIZE, t_dropout)

    teacher_model.load_state_dict(t_ckpt["state_dict"], strict=True)
    teacher_model.to(DEVICE).eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
    KD_ACTIVE = True
    print(f"Teacher détecté -> Knowledge Distillation ACTIVE ({t_ckpt['model_name']} @{TEACHER_IMG_SIZE}x{TEACHER_IMG_SIZE}, layers={t_layer_indices})")
else:
    print("Teacher absent sur Drive -> entraînement Mobile v4 standalone (LoRA r=16 sur 12/12 blocs).")

# Charge à la résolution Teacher si KD actif pour préserver les détails pour le Teacher
train_load_size = TEACHER_IMG_SIZE if KD_ACTIVE else IMG_SIZE
train_tf = QualityBalancedTransform(train_load_size)
train_dl = make_loader(train_df, train_tf, shuffle=True, drop_last=True)
train_eval_dl = make_loader(train_df.sample(min(1500, len(train_df)), random_state=MOB_CFG["seed"]), eval_hq_tf)
val_core_dl = make_loader(val_core_df, eval_hq_tf)
val_reddit_dl = make_loader(val_reddit_df, eval_hq_tf)
val_faces_dl = make_loader(val_faces_df, eval_hq_tf)
val_all_dl = make_loader(val_all_df, eval_hq_tf)

student = MobileDeepfakeDetector(
    backbone_name=MOB_CFG["student_backbone"],
    img_size=IMG_SIZE,
    pretrained=True,
    head_dropout=MOB_CFG["head_dropout"],
    lora_r=MOB_CFG["lora_r"],
    lora_alpha=MOB_CFG["lora_alpha"],
    lora_dropout=MOB_CFG["lora_dropout"],
    lora_last_n_blocks=MOB_CFG["lora_last_n_blocks"],
).to(DEVICE)

n_tot = sum(p.numel() for p in student.parameters())
n_trn = sum(p.numel() for p in student.parameters() if p.requires_grad)
print(f"Student totaux: {n_tot/1e6:.2f}M | Entraînables: {n_trn/1e6:.2f}M ({100*n_trn/n_tot:.2f}%)")

# ------------------------------------------------------------------------------
# 5. Entraînement + Early Stopping OOD composite (core + reddit + faces)
# ------------------------------------------------------------------------------
backbone_trainable = [p for n, p in student.named_parameters() if p.requires_grad and not n.startswith("head.")]
head_trainable = [p for n, p in student.named_parameters() if p.requires_grad and n.startswith("head.")]

optimizer = torch.optim.AdamW(
    [
        {"params": backbone_trainable, "lr": MOB_CFG["lr_lora"]},
        {"params": head_trainable, "lr": MOB_CFG["lr_head"]},
    ],
    weight_decay=MOB_CFG["weight_decay"],
)

total_steps = len(train_dl) * MOB_CFG["epochs"]
warmup_steps = max(1, int(total_steps * MOB_CFG["warmup_ratio"]))
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
)
scaler = torch.amp.GradScaler("cuda", enabled=(not USE_BF16))

ce_loss_fn = nn.CrossEntropyLoss(
    weight=torch.tensor([MOB_CFG["fake_class_weight"], 1.0], device=DEVICE),
    label_smoothing=MOB_CFG["label_smoothing"],
)
kl_loss_fn = nn.KLDivLoss(reduction="batchmean")


@torch.no_grad()
def evaluate_logits(mdl, loader, return_meta: bool = False):
    mdl.eval()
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


best_ckpt_path = Path(MOB_CFG["save_dir"]) / "mobile_v4_lora_best.pt"
best_composite = -1.0
epochs_no_improve = 0

for epoch in range(1, MOB_CFG["epochs"] + 1):
    student.train()
    running_loss = 0.0
    pbar = tqdm(train_dl, desc=f"[Mobile v4] Epoch {epoch}/{MOB_CFG['epochs']}")
    for step_idx, (x_raw, y) in enumerate(pbar, start=1):
        x_raw = x_raw.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        t_logits = None
        if KD_ACTIVE and teacher_model is not None:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                t_logits = teacher_model(x_raw)
        x_s = F.interpolate(x_raw, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False) if x_raw.shape[-1] != IMG_SIZE else x_raw

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            s_logits = student(x_s)
            ce = ce_loss_fn(s_logits, y)
            if t_logits is not None:
                T = MOB_CFG["kd_temp"]
                kd = kl_loss_fn(F.log_softmax(s_logits / T, dim=1), F.softmax(t_logits / T, dim=1)) * (T * T)
                loss = (1.0 - MOB_CFG["kd_alpha"]) * ce + MOB_CFG["kd_alpha"] * kd
            else:
                loss = ce

        if USE_BF16:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), MOB_CFG["grad_clip"])
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), MOB_CFG["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        running_loss += loss.item()
        pbar.set_postfix(loss=f"{running_loss / step_idx:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    lg_tr, lb_tr = evaluate_logits(student, train_eval_dl)
    auc_tr = compute_metrics(torch.softmax(lg_tr, 1)[:, FAKE_CLASS].numpy(), lb_tr)["auc"]
    lg_c, lb_c = evaluate_logits(student, val_core_dl)
    lg_r, lb_r = evaluate_logits(student, val_reddit_dl)
    lg_f, lb_f = evaluate_logits(student, val_faces_dl)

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
            "backbone": MOB_CFG["student_backbone"],
            "img_size": IMG_SIZE,
            "head_dropout": MOB_CFG["head_dropout"],
            "state_dict": student.state_dict(),
            "composite_val_auc": composite,
            "val_breakdown": {"core": mc, "reddit": mr, "faces": mf},
            "kd_active": KD_ACTIVE,
            "classes": {"fake": FAKE_CLASS, "real": REAL_CLASS},
        }, best_ckpt_path)
        print(f"  -> Nouveau meilleur checkpoint sauvegardé (composite={composite:.4f})")
    else:
        epochs_no_improve += 1
        print(f"  -> Pas d'amélioration OOD ({epochs_no_improve}/{MOB_CFG['patience']})")
        if epochs_no_improve >= MOB_CFG["patience"]:
            print("Early stopping déclenché.")
            break

# ------------------------------------------------------------------------------
# 6. Calibration Température + Seuil FPR<=8% + 6 Benchmarks HQ/LQ
# ------------------------------------------------------------------------------
ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
student.load_state_dict(ckpt["state_dict"])
student.to(DEVICE).eval()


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


val_logits, val_labels = evaluate_logits(student, val_all_dl)
TEMPERATURE = fit_temperature(val_logits, val_labels)
val_probs = torch.softmax(val_logits / TEMPERATURE, dim=1)[:, FAKE_CLASS].numpy()
THRESHOLD = find_balanced_threshold(val_probs, val_labels, max_fpr=MOB_CFG["max_target_fpr"])
LOGIT_SHIFT = math.log(THRESHOLD / (1.0 - THRESHOLD))
print(f"\nTEMPERATURE={TEMPERATURE:.4f} | THRESHOLD={THRESHOLD:.4f} (FPR <= {MOB_CFG['max_target_fpr']:.0%}) | LOGIT_SHIFT={LOGIT_SHIFT:+.4f}")

bench_rows = []
hires_reals_probs = []
for bname, df_b in [("test_core", test_core_df), ("test_ood_reddit", test_reddit_df), ("test_faces", test_faces_df)]:
    for qname, tf_q in [("HQ", eval_hq_tf), ("LQ", eval_lq_tf)]:
        dl_b = make_loader(df_b, tf_q, return_meta=True)
        lg_b, lb_b, _, _, dims_b = evaluate_logits(student, dl_b, return_meta=True)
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

print("\n=== BENCHMARKS MOBILE v4 JAMAIS VUS (au seuil calibré centré sur 0.50) ===")
print(pd.DataFrame(bench_rows).to_string(index=False))

if hires_reals_probs:
    hr = np.array(hires_reals_probs)
    print(f"\nVraies photos haute résolution (>=1000 px) : n={len(hr)} | mean P(fake)={hr.mean():.4f} | FPR={float((hr >= THRESHOLD).mean()):.2%}")

if len(custom_ood_df) > 0:
    ood_dl = make_loader(custom_ood_df, eval_hq_tf, return_meta=True)
    lg_o, lb_o, _, _, _ = evaluate_logits(student, ood_dl, return_meta=True)
    pr_o = torch.softmax(lg_o / TEMPERATURE, dim=1)[:, FAKE_CLASS].numpy()
    print("\n=== CUSTOM OOD (Drive/deepfake_custom) ===")
    print(compute_metrics(pr_o, lb_o, threshold=THRESHOLD))

# ------------------------------------------------------------------------------
# 7. Fusion LoRA + Export ONNX Opset 17 (FP32 + INT8 SANS Conv ni Head)
# ------------------------------------------------------------------------------
merged_student = copy.deepcopy(student).cpu().merge_lora().eval()
if hasattr(timm.layers, "set_fused_attn"):
    timm.layers.set_fused_attn(False)


class CalibratedMobileONNX(nn.Module):
    def __init__(self, base: nn.Module, temperature: float, logit_shift: float):
        super().__init__()
        self.base = base
        self.inv_temp = float(1.0 / max(temperature, 1e-4))
        self.register_buffer("shift", torch.tensor([-0.5 * logit_shift, 0.5 * logit_shift], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) * self.inv_temp + self.shift


export_base = MobileDeepfakeDetector(
    backbone_name=MOB_CFG["student_backbone"],
    img_size=IMG_SIZE,
    pretrained=False,
    head_dropout=MOB_CFG["head_dropout"],
    lora_r=0,
)
export_base.load_state_dict(merged_student.state_dict(), strict=True)
export_base.eval().cpu()

wrapped = CalibratedMobileONNX(export_base, TEMPERATURE, LOGIT_SHIFT).eval()
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

fp32_path = Path("/content/mobile_detector_v4_fp32.onnx")
int8_path = Path("/content/mobile_detector_v4_int8.onnx")

torch.onnx.export(
    wrapped,
    dummy,
    str(fp32_path),
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,
)

# Exclure les nœuds Conv (patch_embed.proj) ET la tête finale (head) pour préserver l'AUC en INT8
m_fp32 = onnx.load(str(fp32_path))
exclude_nodes = [
    n.name for n in m_fp32.graph.node
    if n.op_type == "Conv" or "head" in n.name.lower() or "classifier" in n.name.lower()
]
print(f"\nNœuds exclus de la quantification INT8 : {exclude_nodes}")

quantize_dynamic(
    model_input=str(fp32_path),
    model_output=str(int8_path),
    weight_type=QuantType.QUInt8,
    nodes_to_exclude=exclude_nodes,
)
m_int8 = onnx.load(str(int8_path))
assert all(n.op_type != "ConvInteger" for n in m_int8.graph.node), "ConvInteger détecté dans le graphe INT8 !"

with torch.no_grad():
    pt_out = wrapped(dummy).numpy()
sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
print(f"FP32: {fp32_path.stat().st_size/(1024**2):.2f} Mo | INT8: {int8_path.stat().st_size/(1024**2):.2f} Mo")
print(f"Diff max PyTorch vs FP32: {np.abs(pt_out - sess_fp32.run(['logits'], {'input': dummy.numpy()})[0]).max():.2e}")
print(f"Diff max PyTorch vs INT8: {np.abs(pt_out - sess_int8.run(['logits'], {'input': dummy.numpy()})[0]).max():.2e}")


def eval_ort_subset(sess: ort.InferenceSession, df_sub: pd.DataFrame):
    probs, labels, times = [], [], []
    for _, row in df_sub.iterrows():
        with Image.open(row["path"]) as im:
            t = eval_hq_tf(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0).numpy()
        t0 = time.perf_counter()
        lg = sess.run(["logits"], {"input": t})[0][0]
        times.append((time.perf_counter() - t0) * 1000.0)
        ex = np.exp(lg - lg.max())
        probs.append(float(ex[FAKE_CLASS] / ex.sum()))
        labels.append(int(row["label"]))
    m = compute_metrics(np.array(probs), np.array(labels), threshold=0.5)
    m["lat_ms"] = float(np.median(times))
    return m


ort_compare = {}
for bname, df_b in [("test_core", test_core_df), ("test_ood_reddit", test_reddit_df), ("test_faces", test_faces_df)]:
    sub = df_b.sample(min(200, len(df_b)), random_state=42)
    m32 = eval_ort_subset(sess_fp32, sub)
    m8 = eval_ort_subset(sess_int8, sub)
    ort_compare[bname] = {"fp32": m32, "int8": m8}
    print(
        f"[{bname:15s}] FP32 AUC={m32['auc']:.4f} (Rec={m32['recall_fake']:.3f}, FPR={m32['fpr_real']:.3f}, {m32['lat_ms']:.1f}ms) | "
        f"INT8 AUC={m8['auc']:.4f} (Rec={m8['recall_fake']:.3f}, FPR={m8['fpr_real']:.3f}, {m8['lat_ms']:.1f}ms) | dAUC={m8['auc']-m32['auc']:+.4f}"
    )

save_dir = Path(MOB_CFG["save_dir"])
dst_fp32 = save_dir / "mobile_detector_fp32.onnx"
dst_int8 = save_dir / "mobile_detector_int8.onnx"
shutil.copy2(fp32_path, dst_fp32)
shutil.copy2(int8_path, dst_int8)

meta_path = save_dir / "mobile_detector_meta.json"
meta_path.write_text(json.dumps({
    "version": "v4_balanced_lora16",
    "backbone": MOB_CFG["student_backbone"],
    "img_size": IMG_SIZE,
    "mean": list(MEAN),
    "std": list(STD),
    "classes": {"fake": FAKE_CLASS, "real": REAL_CLASS},
    "temperature_raw": TEMPERATURE,
    "threshold_raw_before_shift": THRESHOLD,
    "logit_shift_applied_in_onnx": LOGIT_SHIFT,
    "threshold_in_app": 0.50,
    "kd_active": KD_ACTIVE,
    "nodes_excluded_int8": exclude_nodes,
    "benchmarks_hq_lq": bench_rows,
    "ort_fp32_vs_int8": ort_compare,
    "fp32_mb": round(dst_fp32.stat().st_size / (1024 ** 2), 2),
    "int8_mb": round(dst_int8.stat().st_size / (1024 ** 2), 2),
}, indent=2), encoding="utf-8")

print("\nArtefacts Mobile v4 sauvegardés sur Drive :")
print(" ", dst_fp32)
print(" ", dst_int8)
print(" ", meta_path)
