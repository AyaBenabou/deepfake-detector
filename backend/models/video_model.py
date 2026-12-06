"""Modèle VIDÉO (stub prêt à recevoir tes poids).

Point d'entrée attendu par main.py : analyze(data: bytes) -> dict via build_response(...).
"""
from .fusion import build_response


def is_ready() -> bool:
    return False


def analyze(data: bytes) -> dict:
    return build_response(
        modalite="video",
        score=0.5,
        fiabilite="faible",
        heatmap=None,
        segments=[],  # ex : [{"debut": 1.2, "fin": 2.8, "score": 0.9}]
        explication="Modèle vidéo non encore branché (stub).",
        stub=True,
    )
