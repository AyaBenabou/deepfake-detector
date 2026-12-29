"""AI-generated text detection with exact, model-derived explanations.

The trained pipeline is TF-IDF (word 1-2 grams + character 3-5 grams) followed by a
logistic regression. Because that classifier is linear, its log-odds decompose exactly:

    logit(P(IA)) = intercept + sum(coefficient_i * tfidf_i)

Each feature's contribution is shared between its occurrences in the text, then between
the characters it covers. The highlighted words therefore add up to the real decision of
the model (see ``tests/test_text.py``); nothing here is a heuristic or a canned reason.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import importlib.util
from pathlib import Path
import re
import threading
from typing import Any

from .fusion import build_response


BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR_CANDIDATES = (
    BACKEND_DIR / "weights" / "text_detector",
    BACKEND_DIR / "models" / "detecteur AI dans les texte",
)
MODEL_DIR = MODEL_DIR_CANDIDATES[0]
TEXT_MODEL_NAME = "TF-IDF + régression logistique"
TEXT_MODEL_FILE = "modele_tfidf.joblib"
REQUIRED_FILES = (TEXT_MODEL_FILE, "config_detector.json", "detector.py")

MAX_TEXT_CHARS = 20_000
MAX_TERMS_PER_SIDE = 8

LOAD_LOCK = threading.Lock()
SENTENCE_END = re.compile(r"[.!?…]+[\"'»)\]]*\s+")


class TextInputError(Exception):
    """Raised when the submitted text cannot be analysed (empty, too short, too long)."""


class TextModelUnavailableError(Exception):
    """Raised when the text model or one of its dependencies cannot be loaded."""


def _resolve_model_dir() -> Path | None:
    for candidate in MODEL_DIR_CANDIDATES:
        if all((candidate / name).is_file() for name in REQUIRED_FILES):
            return candidate
    return None


def text_model_path() -> Path | None:
    model_dir = _resolve_model_dir()
    return model_dir / TEXT_MODEL_FILE if model_dir is not None else None


@lru_cache(maxsize=1)
def _load_detector() -> tuple[Any, Any]:
    """Return (detector module, AITextDetector) from the trained model folder."""
    model_dir = _resolve_model_dir()
    if model_dir is None:
        raise TextModelUnavailableError(f"Modèle texte manquant : {TEXT_MODEL_FILE}")
    try:
        spec = importlib.util.spec_from_file_location("ai_text_detector", model_dir / "detector.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, module.AITextDetector(model_dir)
    except Exception as exc:
        raise TextModelUnavailableError(
            "Impossible de charger le modèle texte. Vérifiez que scikit-learn et joblib sont installés."
        ) from exc


def load_detector() -> tuple[Any, Any]:
    with LOAD_LOCK:
        return _load_detector()


def _lower_with_offsets(text: str) -> tuple[str, list[int]]:
    """Lowercase ``text`` and map every resulting character to its source index."""
    offsets = [index for index, char in enumerate(text) for _ in char.lower()]
    return text.lower(), offsets


def _word_ngrams(lowered: str, vectorizer: Any) -> dict[str, list[list[int]]]:
    tokens = [(m.group(), range(*m.span())) for m in re.finditer(vectorizer.token_pattern, lowered)]
    occurrences: dict[str, list[list[int]]] = defaultdict(list)
    shortest, longest = vectorizer.ngram_range
    for size in range(shortest, longest + 1):
        for start in range(len(tokens) - size + 1):
            group = tokens[start : start + size]
            term = " ".join(token for token, _ in group)
            occurrences[term].append([i for _, span in group for i in span])
    return occurrences


def _char_ngrams(lowered: str, vectorizer: Any) -> dict[str, list[list[int]]]:
    occurrences: dict[str, list[list[int]]] = defaultdict(list)
    shortest, longest = vectorizer.ngram_range
    for size in range(shortest, longest + 1):
        for start in range(len(lowered) - size + 1):
            term = lowered[start : start + size]
            if term in vectorizer.vocabulary_:
                occurrences[term].append([start + i for i, char in enumerate(term) if not char.isspace()])
    return occurrences


def _split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in SENTENCE_END.finditer(text):
        spans.append((start, match.end()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def explain(text: str, pipeline: Any) -> dict[str, Any]:
    """Decompose the log-odds of ``pipeline`` for one already cleaned ``text``."""
    union, classifier = pipeline.steps[0][1], pipeline.steps[-1][1]
    coefficients = classifier.coef_[0]
    lowered, offsets = _lower_with_offsets(text)

    per_char = [0.0] * len(text)
    families: dict[str, float] = {}
    terms: list[dict[str, Any]] = []
    column = 0
    for name, vectorizer in union.transformer_list:
        is_word = vectorizer.analyzer == "word"
        locate = _word_ngrams if is_word else _char_ngrams
        occurrences = locate(lowered, vectorizer)
        names = vectorizer.get_feature_names_out()
        row = vectorizer.transform([text]).tocsr()

        total = 0.0
        for index, value in zip(row.indices, row.data):
            contribution = float(coefficients[column + index] * value)
            total += contribution
            places = occurrences[names[index]]
            for characters in places:
                share = contribution / len(places) / len(characters)
                for position in characters:
                    per_char[offsets[position]] += share
            if is_word:
                terms.append({"term": str(names[index]), "count": len(places), "contribution": contribution})
        families["words" if is_word else "characters"] = total
        column += len(names)

    tokens = [
        {"text": m.group(), "start": m.start(), "contribution": sum(per_char[m.start() : m.end()])}
        for m in re.finditer(r"\S+", text)
    ]
    sentences = [
        {"text": text[start:end].strip(), "start": start, "contribution": sum(per_char[start:end])}
        for start, end in _split_sentences(text)
    ]
    terms.sort(key=lambda item: item["contribution"])
    human_terms = [t for t in terms if t["contribution"] < 0][:MAX_TERMS_PER_SIDE]
    ai_terms = [t for t in reversed(terms) if t["contribution"] > 0][:MAX_TERMS_PER_SIDE]

    intercept = float(classifier.intercept_[0])
    return {
        "method": "linear_contributions",
        "unit": "log-odds",
        "intercept": intercept,
        "logit": intercept + sum(families.values()),
        "ai_push": sum(t["contribution"] for t in tokens if t["contribution"] > 0),
        "human_push": sum(t["contribution"] for t in tokens if t["contribution"] < 0),
        "families": families,
        "tokens": tokens,
        "sentences": sentences,
        "top_terms": {"ai": ai_terms, "human": human_terms},
    }


def _round_floats(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: _round_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_floats(item) for item in value]
    return value


def _score_to_label(score: float, config: dict[str, Any]) -> str:
    """Map the score to the labels shared with the audio and video services."""
    if score >= config["seuil_ia"]:
        return "probablement généré"
    if score <= config["seuil_humain"]:
        return "probablement réel"
    return "incertain"


def _score_to_verdict(score: float, config: dict[str, Any]) -> str:
    if score >= config["seuil_ia"]:
        return "genere"
    if score <= config["seuil_humain"]:
        return "reel"
    return "incertain"


def _build_summary(label: str, explanation: dict[str, Any]) -> str:
    """Describe the measured contributions; every quoted term comes from the model."""

    def quote(side: str) -> str:
        return ", ".join(f"«\u00a0{item['term']}\u00a0»" for item in explanation["top_terms"][side][:3])

    ai_terms, human_terms = quote("ai"), quote("human")
    if label == "probablement généré":
        lead = "Les formulations de ce texte ressemblent davantage aux textes d'IA vus à l'entraînement."
        detail = f" Termes ayant le plus pesé vers l'IA : {ai_terms}." if ai_terms else ""
    elif label == "probablement réel":
        lead = "Les formulations de ce texte ressemblent davantage aux textes humains vus à l'entraînement."
        detail = f" Termes ayant le plus pesé vers l'humain : {human_terms}." if human_terms else ""
    else:
        lead = "Les indices se compensent : le modèle ne tranche pas."
        detail = f" Vers l'IA : {ai_terms}." if ai_terms else ""
        detail += f" Vers l'humain : {human_terms}." if human_terms else ""
    return lead + detail


def text_limits() -> dict[str, int]:
    """Input limits, or an empty dict when the model cannot be loaded."""
    try:
        _, detector = load_detector()
    except TextModelUnavailableError:
        return {}
    return {"min_words": detector.config["longueur_min_mots"], "max_chars": MAX_TEXT_CHARS}


def is_ready() -> bool:
    return bool(text_limits())


def model_status() -> list[dict[str, Any]]:
    return [
        {
            "name": TEXT_MODEL_NAME,
            "available": is_ready(),
            "file": TEXT_MODEL_FILE,
        }
    ]


def predict_text(raw_text: str) -> dict[str, Any]:
    """Classify a text and return the common JSON contract plus its explanation."""
    if not raw_text.strip():
        raise TextInputError("Le texte est vide.")
    if len(raw_text) > MAX_TEXT_CHARS:
        raise TextInputError(f"Texte trop long : {MAX_TEXT_CHARS} caractères maximum.")

    module, detector = load_detector()
    text = module.clean_text(raw_text)
    word_count = len(text.split())
    minimum = detector.config["longueur_min_mots"]
    if word_count < minimum:
        raise TextInputError(f"Texte trop court : {minimum} mots minimum ({word_count} reçus).")

    score = float(detector.modele.predict_proba([text])[0, 1])
    label = _score_to_label(score, detector.config)
    verdict = _score_to_verdict(score, detector.config)
    explanation = explain(text, detector.modele)
    fiabilite = "elevee" if word_count >= 120 else ("moyenne" if word_count >= minimum else "faible")

    return build_response(
        modalite="text",
        score=score,
        fiabilite=fiabilite,
        heatmap=None,
        segments=[],
        explication=_build_summary(label, explanation),
        stub=False,
        confidence=max(score, 1 - score),
        word_count=word_count,
        thresholds={"human": detector.config["seuil_humain"], "ai": detector.config["seuil_ia"]},
        explanation=_round_floats(explanation),
        models={TEXT_MODEL_NAME: score},
        label_override=label,
        verdict_override=verdict,
    )
