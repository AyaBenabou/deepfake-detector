# Détection de contenus synthétiques par IA

Projet ENSMR – Mines Rabat. Application mobile **React Native (Expo)** couplée à une API **FastAPI** pour détecter les contenus générés par IA (texte, image, audio et vidéo), estimer leur probabilité de synthèse et expliquer la décision.

Cahier des charges : [`docs/cahier_des_charges.pdf`](docs/cahier_des_charges.pdf)

## Équipe

BENABOU Aya · BELMABKHOUT Chaimae · CARIOU Baptiste · HAJJI Amine

## Architecture minimale

| Dossier | Rôle |
|---|---|
| `mobile/` | Application mobile **React Native (Expo)** : analyse de texte, import image/audio/vidéo, score, explication, historique et statistiques gardés sur le téléphone |
| `backend/` | API REST **FastAPI** (`main.py`) + services d’inférence découplés (`services/text.py`, `services/image.py`, `services/audio.py`, `services/video.py`) |
| `backend/models/` | Checkpoints PyTorch locaux (**non versionnés** dans Git) : `best_audio_model.pth`, `mobile_detector_int8.onnx` (image, à copier depuis `mobile/assets/models/` de la branche `main`), `gend_clip_l14.xml/.bin` et `face_detection_yunet.onnx` (vidéo, voir « Modèle vidéo ») |
| `backend/models/detecteur AI dans les texte/` | Modèle texte (TF-IDF + régression logistique), versionné dans Git |
| `audio/` | Script d’entraînement et d’évaluation audio (`01_exploration_audio_deepfake.py`, ResNet-18 sur Log-Mel 16 kHz) |
| `docs/` | Cahier des charges, rapport, figures |

### Justification des choix techniques
* **Client-serveur (v1)** : l’inférence PyTorch et le prétraitement audio (16 kHz + Log-Mel HTK) tournent côté API Python pour garantir zéro dérive entre l’entraînement Colab et la production mobile.
* **FastAPI** : architecture stateless sans base de données ni templates HTML, validation stricte et documentation interactive auto-générée sur `/docs`.
* **Endpoint unifié `POST /api/analyze`** : détecte automatiquement le type de média (audio ou vidéo) selon l’extension, tout en conservant des routes dédiées `/api/audio/analyze` et `/api/video/analyze`.

## Contrat de sortie API

```json
{
  "media_type": "audio",
  "score": 0.87,
  "label": "probablement généré",
  "segments_suspects": [{"t_debut": 0.0, "t_fin": 4.0, "score": 0.93}],
  "explication": "Anomalies spectrales caractéristiques d'une voix synthétique détectées...",
  "duration_seconds": 6.5,
  "elapsed_seconds": 0.09,
  "models": {"ResNet18-Audio": 0.87}
}
```

`score` ∈ [0, 1] (`1` = généré par IA). Niveaux : `probablement réel` (≤ 0.4), `incertain` (0.4 – 0.6), `probablement généré` (≥ 0.6). Pour le texte, les seuils sont 0.2 et 0.8 (`config_detector.json`) : hors du corpus HC3, le modèle est trop sûr de lui.

### Analyse de texte : `POST /api/text/analyze`

Requête : `{"text": "..."}` (50 mots minimum, 20 000 caractères maximum, sinon `422`).

La réponse reprend `media_type`, `score`, `label`, `explication`, et ajoute `confidence` (probabilité de la classe la plus probable), `word_count`, `thresholds` et `explanation` :

| Champ de `explanation` | Contenu |
|---|---|
| `intercept`, `logit` | Point de départ et total du modèle, en log-odds (`score = sigmoïde(logit)`) |
| `tokens`, `sentences` | Contribution de chaque mot ou phrase : positive vers l'IA, négative vers l'humain |
| `top_terms` | Mots et expressions les plus influents dans chaque sens |
| `families` | Part des mots et part des suites de caractères |

Le classifieur est linéaire : `intercept` + la somme des contributions redonne exactement `logit`. L'explication est donc le calcul du modèle lui-même. Vérification : `python -m unittest discover tests` depuis `backend/`.

Pour la vidéo, `frames` donne le score de chaque image analysée ; pour l'audio, `segments` donne celui de chaque fenêtre de 4 s.

### Explicabilité (XAI)

Chaque explication est calculée à partir du modèle déployé :

| Modalité | Modèle | Méthode |
|---|---|---|
| Texte | TF-IDF + régression logistique | Contributions linéaires exactes par mot et par phrase |
| Image | `mobile_detector_int8.onnx` (repris de `main`) | Occlusion : chaque zone est masquée et le modèle relancé |
| Audio | ResNet-18 Log-Mel | Occlusion par demi-seconde et par bande de fréquences |
| Vidéo | YuNet (visages) + GenD CLIP ViT-L/14 | Occlusion du visage le plus influent, sur une grille de 4 × 4 zones |

Pour l'image, l'audio et la vidéo, `explanation` contient `heatmaps` (JPEG en base64, rouge vers l'IA, bleu vers le réel) et `check`, une contre-épreuve : le score avant et après masquage des zones désignées. Sur l'audio, Grad-CAM a été écarté : ses zones ne pesaient pas plus que des zones tirées au hasard.

### Modèle vidéo

Le visage le plus grand est cherché dans 32 images réparties sur la vidéo, puis 8 visages alignés sont notés par [GenD](https://huggingface.co/yermandy/GenD_CLIP_L_14) (licence MIT). La dernière couche a été réentraînée sur 320 vidéos DFDC (`backend/models/gend_head.json`) et le score est calibré sur 160 vidéos de développement (Celeb-DF v2 et DFDC).

Il remplace EfficientNet-B0 + ResNet50, qui ne repéraient que 1 vidéo truquée sur 160 (AUC 0,50 sur Celeb-DF v2 et 0,45 sur DFDC). L'évaluation finale du nouveau modèle sur les mêmes 320 vidéos de test est en cours.

Installation (une fois par machine, 1,2 Go à télécharger, 0,6 Go conservé), depuis `backend/` :

```powershell
python scripts/install_video_model.py
```

Mesurer le modèle sur ses propres vidéos : `python scripts/evaluate_video.py DOSSIER_REEL DOSSIER_FAUX`.

Limites : le modèle cherche les visages échangés ou retouchés. Une vidéo sans visage est refusée, et une vidéo entièrement générée (Sora, Veo...) peut obtenir un score bas.

## Démarrer le projet

### 1. Lancer l’API FastAPI

```powershell
cd backend
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/install_video_model.py   # première fois seulement
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

* Documentation Swagger interactive : <http://127.0.0.1:8000/docs>
* État des modèles chargés : <http://127.0.0.1:8000/api/status>

> **Note formats audio :** `WAV`, `MP3`, `OGG`, `OPUS` et `FLAC` fonctionnent nativement via `soundfile`. Pour supporter aussi `M4A`/`AAC` (notes vocales iOS), installez `ffmpeg` sur la machine serveur.

### 2. Lancer l’application mobile React Native (Expo)

```powershell
cd mobile
npm install
npx expo start
```

1. Scannez le QR code avec l’application **Expo Go** sur votre smartphone (sur le même Wi-Fi que le PC).
2. L’application trouve seule l’adresse du PC. En cas d’échec, appuyez sur l'icône **Réglages** en haut à droite et renseignez l’IP locale de votre PC (ex. `http://192.168.1.25:8000`), puis **Enregistrer et tester**.
3. Collez un texte (onglet **Texte**) ou importez une image, un audio ou une vidéo (onglet **Média**), puis lancez l’analyse.

## Travailler en équipe

Voir [CONTRIBUTING.md](CONTRIBUTING.md).
