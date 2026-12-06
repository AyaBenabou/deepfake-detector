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
) -> dict:
    """Construit la réponse JSON standard renvoyée par l'API stateless."""
    score = max(0.0, min(1.0, float(score)))
    return {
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
