"""Export the trained TF-IDF + LogisticRegression text detector to compact JSON for Edge JS.

Produces ``mobile/assets/models/text_tfidf.json`` containing the exact vocabulary,
IDF weights, linear coefficients, intercept and verdict thresholds so the React Native
app can run 100 % offline (even inside Expo Go) with identical predictions and exact
word/sentence-level explanations.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
TEXT_DIR = BACKEND_DIR / "models" / "detecteur AI dans les texte"
OUT_PATH = REPO_ROOT / "mobile" / "assets" / "models" / "text_tfidf.json"


def export_text_model() -> Path:
    model_path = TEXT_DIR / "modele_tfidf.joblib"
    config_path = TEXT_DIR / "config_detector.json"
    if not model_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Missing text detector files in {TEXT_DIR}")

    pipeline = joblib.load(model_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    union = pipeline.steps[0][1]
    clf = pipeline.steps[-1][1]
    coefs = clf.coef_[0]
    intercept = float(clf.intercept_[0])

    payload: dict = {
        "version": 1,
        "model_name": "TF-IDF + régression logistique (Edge JS)",
        "intercept": round(intercept, 6),
        "thresholds": {
            "human": float(config["seuil_humain"]),
            "ai": float(config["seuil_ia"]),
        },
        "min_words": int(config["longueur_min_mots"]),
        "max_chars": 20000,
        "word": {},
        "char": {},
    }

    offset = 0
    for _, vectorizer in union.transformer_list:
        is_word = vectorizer.analyzer == "word"
        names = vectorizer.get_feature_names_out()
        idfs = vectorizer.idf_
        target = payload["word"] if is_word else payload["char"]
        for idx, term in enumerate(names):
            coef = float(coefs[offset + idx])
            idf = float(idfs[idx])
            target[str(term)] = [round(idf, 5), round(coef, 5)]
        offset += len(names)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Exported {OUT_PATH} ({size_mb:.2f} Mo) — word={len(payload['word'])}, char={len(payload['char'])}")
    return OUT_PATH


if __name__ == "__main__":
    export_text_model()
