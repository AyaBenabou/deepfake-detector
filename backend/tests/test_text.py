"""Checks for the text service. Run from backend/: python -m unittest discover tests"""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.text import MAX_TEXT_CHARS, TextInputError, _score_to_label, load_detector, predict_text, explain  # noqa: E402

AI_STYLE = (
    "L'intelligence artificielle est un domaine en pleine évolution qui transforme de nombreux secteurs. "
    "Il est important de noter que cette technologie offre des avantages considérables, notamment en matière "
    "d'automatisation et d'analyse de données. Cependant, elle soulève également des questions éthiques "
    "importantes. En conclusion, il est essentiel de trouver un équilibre entre innovation et responsabilité "
    "afin de garantir un développement durable et bénéfique pour tous."
)
HUMAN_STYLE = (
    "Bon, hier j'ai pris le train de 7h pour aller voir ma mère à Lyon et franchement quelle galère ! "
    "Le contrôleur a mis trois plombes à passer, le chauffage marchait pas, et mon voisin ronflait comme un "
    "sonneur. J'ai fini par changer de wagon à Mâcon. Bref, on est arrivés avec 40 minutes de retard, et "
    "évidemment plus de tram. Du coup j'ai marché sous la pluie, trempé jusqu'aux os."
)
# Emoji, characters that grow when lowercased, repeated spaces and a URL.
UNUSUAL = "İstanbul 😀 ( test )  https://exemple.fr ΑΣ ﬁn… " * 12


class ExplanationIsFaithful(unittest.TestCase):
    def test_contributions_add_up_to_the_model_decision(self):
        module, detector = load_detector()
        for raw in (AI_STYLE, HUMAN_STYLE, UNUSUAL):
            text = module.clean_text(raw)
            result = explain(text, detector.modele)
            expected = float(detector.modele.decision_function([text])[0])
            with self.subTest(text=text[:30]):
                self.assertAlmostEqual(result["logit"], expected, places=6)
                for level in ("tokens", "sentences"):
                    total = sum(item["contribution"] for item in result[level])
                    self.assertAlmostEqual(result["intercept"] + total, expected, places=6)

    def test_tokens_locate_the_analysed_text(self):
        module, _ = load_detector()
        text = module.clean_text(AI_STYLE)
        tokens = predict_text(AI_STYLE)["explanation"]["tokens"]
        self.assertEqual(" ".join(t["text"] for t in tokens), text)


class Prediction(unittest.TestCase):
    def test_score_matches_the_shipped_detector(self):
        _, detector = load_detector()
        for text in (AI_STYLE, HUMAN_STYLE):
            result = predict_text(text)
            self.assertEqual(result["score"], detector.predict(text)["score_ia"])
            logit = result["explanation"]["logit"]
            self.assertAlmostEqual(result["score"], 1 / (1 + math.exp(-logit)), places=3)

    def test_labels(self):
        self.assertEqual(predict_text(AI_STYLE)["label"], "probablement généré")
        self.assertEqual(predict_text(HUMAN_STYLE)["label"], "probablement réel")

    def test_labels_follow_the_configured_thresholds(self):
        _, detector = load_detector()
        config = detector.config
        for score, label in (
            (config["seuil_humain"], "probablement réel"),
            (config["seuil_humain"] + 0.01, "incertain"),
            (config["seuil_ia"] - 0.01, "incertain"),
            (config["seuil_ia"], "probablement généré"),
        ):
            self.assertEqual(_score_to_label(score, config), label)

    def test_rejects_unusable_input(self):
        for text in ("", "  \n ", "trop court", "a " * MAX_TEXT_CHARS):
            with self.subTest(text=text[:12]), self.assertRaises(TextInputError):
                predict_text(text)


if __name__ == "__main__":
    unittest.main()
