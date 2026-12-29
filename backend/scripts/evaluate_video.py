"""Measure the deployed video detector on labelled videos.

Run from backend/: python scripts/evaluate_video.py REAL_FOLDER FAKE_FOLDER [--results scores.json]

Uses the code of the API (models/video_model.py), without the explanation. With --results, scores
are saved as they come and an interrupted evaluation resumes. Use videos absent from the training:
see "Modèle vidéo" in the README.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.video_model import FAKE_THRESHOLD, REAL_THRESHOLD, VideoDecodeError, score_video  # noqa: E402

EXTENSIONS = {".mp4", ".mov", ".avi"}


def report(real: list[float], fake: list[float]) -> dict[str, object]:
    """Metrics at 0.5, where every video gets a class, "fake" being the positive class."""
    tp, fn = sum(s >= 0.5 for s in fake), sum(s < 0.5 for s in fake)
    fp, tn = sum(s >= 0.5 for s in real), sum(s < 0.5 for s in real)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if fake else 0.0
    wins = sum((f > r) + 0.5 * (f == r) for f in fake for r in real)
    everything = real + fake
    decided = [s for s in everything if s <= REAL_THRESHOLD or s >= FAKE_THRESHOLD]
    right = sum(s <= REAL_THRESHOLD for s in real) + sum(s >= FAKE_THRESHOLD for s in fake)
    return {
        "videos": len(everything),
        "accuracy": round((tp + tn) / len(everything), 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / (precision + recall), 3) if tp else 0.0,
        "auc": round(wins / (len(real) * len(fake)), 3),
        "confusion [[TN, FP], [FN, TP]]": [[tn, fp], [fn, tp]],
        "part annoncée incertaine": round(1 - len(decided) / len(everything), 3),
        "accuracy hors incertains": round(right / len(decided), 3) if decided else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("real", type=Path)
    parser.add_argument("fake", type=Path)
    parser.add_argument("--results", type=Path)
    options = parser.parse_args()

    saved = json.loads(options.results.read_text()) if options.results and options.results.exists() else {}
    scores: dict[str, list[float]] = {"real": [], "fake": []}
    skipped = 0
    for kind, folder in (("real", options.real), ("fake", options.fake)):
        for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS):
            key = str(path.resolve())
            if key not in saved:
                try:
                    saved[key] = score_video(path)["score"]
                except VideoDecodeError as exc:
                    print(f"ignorée : {path.name} ({exc})")
                    saved[key] = None
                if options.results:
                    options.results.write_text(json.dumps(saved))
            if saved[key] is None:
                skipped += 1
            else:
                scores[kind].append(saved[key])
    if not scores["real"] or not scores["fake"]:
        raise SystemExit("Il faut au moins une vidéo analysable dans chaque dossier.")
    for name, value in report(scores["real"], scores["fake"]).items():
        print(f"{name}: {value}")
    print(f"vidéos ignorées: {skipped}")


if __name__ == "__main__":
    main()
