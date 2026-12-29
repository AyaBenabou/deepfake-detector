import json
import re
import unicodedata
from pathlib import Path

import joblib


def clean_text(text):
    """Normalise un texte sans supprimer son contenu linguistique."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    # Caractères Unicode invisibles (zero-width, BOM, direction marks).
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    # HC3 contient des espaces avant la ponctuation (" ." " ,") : sans cette
    # normalisation, le modèle apprend la mise en forme au lieu du style.
    text = re.sub(r" +([.,;:!?])", r"\1", text)
    return text.strip()


def verdict_depuis_score(score, config):
    if score >= config["seuil_ia"]:
        return "PROBABLEMENT IA"
    if score <= config["seuil_humain"]:
        return "PROBABLEMENT HUMAIN"
    return "INCERTAIN"


class AITextDetector:
    def __init__(self, dossier_modele):
        dossier = Path(dossier_modele)
        chemin_modele = dossier / "modele_tfidf.joblib"
        chemin_config = dossier / "config_detector.json"
        if not chemin_modele.is_file() or not chemin_config.is_file():
            raise FileNotFoundError(
                "Le dossier doit contenir modele_tfidf.joblib et config_detector.json."
            )
        # Ne charger que des fichiers joblib de confiance.
        self.modele = joblib.load(chemin_modele)
        self.config = json.loads(chemin_config.read_text(encoding="utf-8"))

    def predict(self, texte):
        texte = clean_text(texte)
        if not texte:
            raise ValueError("Le texte est vide.")
        nombre_mots = len(texte.split())
        minimum = self.config["longueur_min_mots"]
        if nombre_mots < minimum:
            return {"verdict": "INCERTAIN", "score_ia": None,
                    "message": f"Texte trop court : {minimum} mots minimum.",
                    "nombre_mots": nombre_mots}
        score = float(self.modele.predict_proba([texte])[0, 1])
        return {"verdict": verdict_depuis_score(score, self.config),
                "score_ia": round(score, 4),
                "message": "Estimation indicative, pas une preuve d'auteur.",
                "nombre_mots": nombre_mots}
