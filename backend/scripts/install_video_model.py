"""Install the video models (once per machine): YuNet face detector and GenD face-forgery weights.

Run from backend/: python scripts/install_video_model.py

Needs about 1.9 GB of free disk space during the installation, 0.6 GB afterwards. An interrupted
download resumes where it stopped. To avoid downloading on every machine, copy the two files
``weights/gend_clip_l14.xml`` and ``weights/gend_clip_l14.bin`` instead.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

URL = "https://huggingface.co/yermandy/GenD_CLIP_L_14/resolve/main/model.safetensors"
SIZE = 1_215_928_160
SHA256 = "d76f0bdfd74a29fe1b1c1b84a80ac92486993e426878e8c7a3944281fbb96833"
FACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
FACE_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
CHUNK = 1024 * 1024


def install_face_detector() -> None:
    from models.video_model import FACE_DETECTOR_PATH

    FACE_DETECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    if FACE_DETECTOR_PATH.is_file():
        return
    with urllib.request.urlopen(FACE_URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != FACE_SHA256:
        raise SystemExit("Le détecteur de visages téléchargé est corrompu ou a changé.")
    FACE_DETECTOR_PATH.write_bytes(content)


def download(target: Path, attempts: int = 100) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(attempts):
        done = target.stat().st_size if target.exists() else 0
        if done >= SIZE:
            return
        request = urllib.request.Request(URL, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                with target.open("ab" if response.status == 206 else "wb") as output:
                    while block := response.read(CHUNK):
                        output.write(block)
                        print(f"\r{output.tell() / SIZE:6.1%} de {SIZE / 1e6:.0f} Mo", end="", flush=True)
        except (urllib.error.URLError, OSError) as exc:
            print(f"\nConnexion interrompue ({exc}), reprise dans 5 s.")
            time.sleep(5)
    raise SystemExit("Téléchargement abandonné. Relancez la commande : il reprendra où il s'est arrêté.")


def verify(path: Path) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(CHUNK):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise SystemExit(f"{path} est corrompu ou a changé. Supprimez ce fichier puis relancez la commande.")


def export(weights: Path) -> None:
    import openvino as ov
    import torch

    from models.gend import load_gend
    from models.video_model import MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    network = load_gend(weights)
    converted = ov.convert_model(network, example_input=torch.zeros(2, 3, 224, 224), input=[-1, 3, 224, 224])
    partial = MODEL_PATH.with_name("partial_" + MODEL_PATH.name)
    ov.save_model(converted, partial, compress_to_fp16=True)
    partial.with_suffix(".bin").replace(MODEL_PATH.with_suffix(".bin"))
    partial.replace(MODEL_PATH)
    print(f"Modèle prêt : {MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, help="fichier model.safetensors déjà téléchargé")
    weights = parser.parse_args().weights
    install_face_detector()
    downloaded = weights is None
    if downloaded:
        weights = Path(__file__).resolve().parent.parent / "weights" / "gend_download.part"
        download(weights)
        print()
    verify(weights)
    export(weights)
    if downloaded:
        weights.unlink()


if __name__ == "__main__":
    main()
