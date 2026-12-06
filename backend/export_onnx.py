"""Exporte backend/weights/effb0_faces.pt vers mobile/assets/models/effb0_faces.onnx.

Le graphe ONNX renvoie deux tenseurs en un seul passage avant (sans rétropropagation) :
  - logits : (1, 2)     -> softmax[0] = P(fake)
  - cam    : (1, 7, 7)  -> Class Activation Map (équivalent Grad-CAM sur EfficientNet-B0)

Usage :
  cd backend
  .venv\\Scripts\\python.exe export_onnx.py
"""
from pathlib import Path

import timm
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
SRC_WEIGHTS = ROOT / "backend" / "weights" / "effb0_faces.pt"
DST_ONNX = ROOT / "mobile" / "assets" / "models" / "effb0_faces.onnx"
FAKE_CLASS = 0


class EffB0WithCAM(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor):
        feats = self.base.forward_features(x)  # (N, 1280, 7, 7)
        logits = self.base.forward_head(feats)  # (N, 2)
        weights = self.base.classifier.weight[FAKE_CLASS].view(1, -1, 1, 1)
        cam = torch.relu((feats * weights).sum(dim=1))  # (N, 7, 7)
        return logits, cam


def main():
    if not SRC_WEIGHTS.exists():
        raise FileNotFoundError(f"Poids introuvables : {SRC_WEIGHTS}")

    base = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    base.load_state_dict(torch.load(str(SRC_WEIGHTS), map_location="cpu", weights_only=True))
    base.eval()

    wrapped = EffB0WithCAM(base).eval()
    dummy = torch.randn(1, 3, 224, 224)

    DST_ONNX.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        dummy,
        str(DST_ONNX),
        input_names=["input"],
        output_names=["logits", "cam"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    size_mb = DST_ONNX.stat().st_size / (1024 * 1024)
    print(f"[export_onnx] Exporté : {DST_ONNX} ({size_mb:.2f} Mo)")

    # Vérification numérique optionnelle si onnxruntime est installé
    try:
        import onnxruntime as ort

        with torch.no_grad():
            pt_logits, pt_cam = wrapped(dummy)
        sess = ort.InferenceSession(str(DST_ONNX), providers=["CPUExecutionProvider"])
        ort_logits, ort_cam = sess.run(None, {"input": dummy.numpy()})
        diff_logits = float((pt_logits.numpy() - ort_logits).__abs__().max())
        diff_cam = float((pt_cam.numpy() - ort_cam).__abs__().max())
        print(f"[export_onnx] Vérification ORT OK : diff_logits={diff_logits:.2e}, diff_cam={diff_cam:.2e}")
    except ImportError:
        print("[export_onnx] (onnxruntime non installé en Python : vérification ignorée)")


if __name__ == "__main__":
    main()
