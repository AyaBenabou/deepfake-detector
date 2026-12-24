"""Règles de scoring (3 bandes) et format de réponse commun à toutes les modalités."""

SEUIL_REEL = 0.35
SEUIL_GENERE = 0.65


def verdict_from_score(score: float) -> str:
    """Code stable pour l'interface : 'reel', 'incertain' ou 'genere'."""
    if score < SEUIL_REEL:
        return "reel"
    if score < SEUIL_GENERE:
        return "incertain"
    return "genere"


def label_from_score(score: float) -> str:
    """Libellé lisible selon les 3 bandes du cahier des charges."""
    labels = {
        "reel": "Probablement réel",
        "incertain": "Incertain",
        "genere": "Probablement généré",
    }
    return labels[verdict_from_score(score)]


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
) -> dict:
    """Construit la réponse JSON standard renvoyée par l'API stateless."""
    score = max(0.0, min(1.0, float(score)))
    response = {
        "modalite": modalite,
        "score": round(score, 4),
        "verdict": verdict_from_score(score),
        "label": label_from_score(score),
        "fiabilite": fiabilite,
        "heatmap": heatmap,
        "segments": segments or [],
        "explication": explication,
        "stub": stub,
    }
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
