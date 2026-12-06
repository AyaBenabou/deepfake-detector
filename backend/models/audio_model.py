"""Modèle AUDIO (stub prêt à recevoir tes poids).

Point d'entrée attendu par main.py : analyze(data: bytes) -> dict via build_response(...).
"""
from .fusion import build_response


def is_ready() -> bool:
    return False


def analyze(data: bytes) -> dict:
    return build_response(
        modalite="audio",
        score=0.5,
        fiabilite="faible",
        heatmap=None,
        segments=[],  # ex : [{"debut": 0.0, "fin": 4.0, "score": 0.85}]
        explication="Modèle audio non encore branché (stub).",
        stub=True,
    )
