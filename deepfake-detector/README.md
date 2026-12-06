# Détection de contenus synthétiques par IA

Projet ENSMR – Mines Rabat. Application mobile **React Native (Expo)** couplée à une API **FastAPI** pour détecter les contenus générés par IA (audio et vidéo), estimer leur probabilité de synthèse et expliquer la décision.

Cahier des charges : [`docs/cahier_des_charges.pdf`](docs/cahier_des_charges.pdf)

## Équipe

BENABOU Aya · BELMABKHOUT Chaimae · CARIOU Baptiste · HAJJI Amine

## Architecture minimale

| Dossier | Rôle |
|---|---|
| `mobile/` | Application mobile **React Native (Expo)** : import audio/vidéo, appel API unifié, score + explication + segments temporels |
| `backend/` | API REST **FastAPI** (`main.py`) + services d’inférence découplés (`services/audio.py`, `services/video.py`) |
| `backend/models/` | Checkpoints PyTorch locaux (**non versionnés** dans Git) : `best_audio_model.pth`, `efficientnet_b0_best.pt`, `resnet50_best.pt` |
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

`score` ∈ [0, 1] (`1` = généré par IA). Niveaux : `probablement réel` (≤ 0.4), `incertain` (0.4 – 0.6), `probablement généré` (≥ 0.6).

## Démarrer le projet

### 1. Lancer l’API FastAPI

```powershell
cd backend
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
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
2. Appuyez sur le bouton **API** en haut à droite de l’application et renseignez l’IP locale de votre PC (ex. `http://192.168.1.25:8000`), puis **Tester la connexion**.
3. Importez un fichier audio ou vidéo et lancez l’analyse.

## Travailler en équipe

Voir [CONTRIBUTING.md](CONTRIBUTING.md).
