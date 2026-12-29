"""Règles de scoring (3 bandes) et format de réponse commun à toutes les modalités."""

from __future__ import annotations

SEUIL_REEL = 0.35
SEUIL_GENERE = 0.65


def verdict_from_score(score: float, seuil_reel: float = SEUIL_REEL, seuil_genere: float = SEUIL_GENERE) -> str:
    """Code stable pour l'interface : 'reel', 'incertain' ou 'genere'."""
    if score < seuil_reel:
        return "reel"
    if score < seuil_genere:
        return "incertain"
    return "genere"


def label_from_score(score: float, seuil_reel: float = SEUIL_REEL, seuil_genere: float = SEUIL_GENERE) -> str:
    """Libellé lisible selon les 3 bandes du cahier des charges."""
    labels = {
        "reel": "Probablement réel",
        "incertain": "Incertain",
        "genere": "Probablement généré",
    }
    return labels[verdict_from_score(score, seuil_reel, seuil_genere)]


def build_response(
    modalite: str,
    score: float,
    explication: str,
    heatmap: str | None = None,
    segments: list[dict] | None = None,
    fiabilite: str = "moyenne",
    stub: bool = False,
    *,
    duration_seconds: float | None = None,
    sampled_frames: int | None = None,
    models: dict[str, float] | None = None,
    device: str | None = None,
    elapsed_seconds: float | None = None,
    filename: str | None = None,
    forensics: dict | None = None,
    explanation: dict | None = None,
    thresholds: dict[str, float] | None = None,
    confidence: float | None = None,
    word_count: int | None = None,
    frames: list[dict] | None = None,
    segments_suspects: list[dict] | None = None,
    width: int | None = None,
    height: int | None = None,
    label_override: str | None = None,
    verdict_override: str | None = None,
) -> dict:
    """Construit la réponse JSON standard renvoyée par l'API stateless.

    Conserve les clés de ``main`` (``modalite``, ``verdict``, ``segments``) et expose
    également celles attendues par la nouvelle UI XAI (``media_type``, ``explanation``,
    ``thresholds``, ``segments_suspects``, ``frames``, ``confidence``, ``word_count``).
    """
    score = max(0.0, min(1.0, float(score)))
    verdict = verdict_override or verdict_from_score(score)
    label = label_override or label_from_score(score)
    response: dict = {
        "modalite": modalite,
        "media_type": modalite,
        "score": round(score, 4),
        "verdict": verdict,
        "label": label,
        "fiabilite": fiabilite,
        "heatmap": heatmap,
        "segments": segments or [],
        "explication": explication,
        "stub": stub,
    }
    if segments_suspects is not None:
        response["segments_suspects"] = segments_suspects
    if thresholds is not None:
        response["thresholds"] = thresholds
    if explanation is not None:
        response["explanation"] = explanation
    if confidence is not None:
        response["confidence"] = round(float(confidence), 4)
    if word_count is not None:
        response["word_count"] = int(word_count)
    if frames is not None:
        response["frames"] = frames
    if width is not None:
        response["width"] = int(width)
    if height is not None:
        response["height"] = int(height)
    if duration_seconds is not None:
        response["duration_seconds"] = round(float(duration_seconds), 2)
    if sampled_frames is not None:
        response["sampled_frames"] = int(sampled_frames)
    if models is not None:
        response["models"] = {k: round(float(v), 4) for k, v in models.items()}
    if device is not None:
        response["device"] = str(device)
    if elapsed_seconds is not None:
        response["elapsed_seconds"] = round(float(elapsed_seconds), 3)
    if filename is not None:
        response["filename"] = filename
    if forensics is not None:
        response["forensics"] = forensics
    return response
