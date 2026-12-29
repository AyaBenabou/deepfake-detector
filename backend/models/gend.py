"""GenD face-forgery network (CLIP ViT-L/14), written in plain PyTorch.

Source: https://huggingface.co/yermandy/GenD_CLIP_L_14 (MIT licence), "Deepfake Detection that
Generalizes Across Benchmarks", WACV 2026. The published weights were trained on FaceForensics++.
The final layer is replaced by ``weights/gend_head.json``, retrained on 320 DFDC videos.

Only ``scripts/install_video_model.py`` and the tests need this file: the API runs the exported
OpenVINO model.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


BACKEND_DIR = Path(__file__).resolve().parent.parent
HEAD_CANDIDATES = (
    BACKEND_DIR / "weights" / "gend_head.json",
    BACKEND_DIR / "models" / "gend_head.json",
)
HEAD_PATH = HEAD_CANDIDATES[0]


def _resolve_head_path() -> Path:
    for candidate in HEAD_CANDIDATES:
        if candidate.is_file():
            return candidate
    return HEAD_PATH


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.layer_norm1 = nn.LayerNorm(width)
        self.layer_norm2 = nn.LayerNorm(width)
        self.self_attn = nn.ModuleDict({k: nn.Linear(width, width) for k in ("q_proj", "k_proj", "v_proj", "out_proj")})
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(width, 4 * width), "fc2": nn.Linear(4 * width, width)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, width = x.shape
        y = self.layer_norm1(x)
        q, k, v = (
            self.self_attn[name](y).view(batch, tokens, self.heads, width // self.heads).transpose(1, 2)
            for name in ("q_proj", "k_proj", "v_proj")
        )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, tokens, width)
        x = x + self.self_attn["out_proj"](y)
        y = self.mlp["fc1"](self.layer_norm2(x))
        return x + self.mlp["fc2"](y * torch.sigmoid(1.702 * y))


class GenD(nn.Module):
    """Returns the margin logit(fake) - logit(real) of every face."""

    def __init__(self, width: int = 1024, heads: int = 16, layers: int = 24):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.patch = nn.Conv2d(3, width, 14, 14, bias=False)
        self.pos = nn.Parameter(torch.zeros(257, width))
        self.pre = nn.LayerNorm(width)
        self.layers = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.post = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = self.pre(torch.cat([self.class_embedding.expand(x.shape[0], 1, -1), x], dim=1) + self.pos)
        for layer in self.layers:
            x = layer(x)
        return self.head(F.normalize(self.post(x[:, 0]), dim=1)).squeeze(1)


def load_gend(path: str | Path) -> GenD:
    """Load the published ``model.safetensors`` with the retrained final layer."""
    from safetensors.torch import load_file

    prefix = "feature_extractor.vision_model."
    renamed = {
        "embeddings.class_embedding": "class_embedding",
        "embeddings.patch_embedding.weight": "patch.weight",
        "embeddings.position_embedding.weight": "pos",
    }
    state = {}
    for key, value in load_file(str(path)).items():
        if key.startswith(prefix) and "position_ids" not in key:
            key = key.removeprefix(prefix)
            key = renamed.get(key) or (
                key.replace("encoder.layers", "layers")
                .replace("pre_layrnorm", "pre")
                .replace("post_layernorm", "post")
            )
            state[key] = value
    head = json.loads(_resolve_head_path().read_text(encoding="utf-8"))
    state["head.weight"] = torch.tensor([head["weight"]])
    state["head.bias"] = torch.tensor([head["bias"]])
    model = GenD()
    model.load_state_dict(state, strict=True)
    return model.eval()
