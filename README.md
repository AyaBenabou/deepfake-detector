# SynthScan — Détecteur de deepfakes multimodal (Texte, Image, Audio & Vidéo)

Application modulaire à **double mode d'exécution** pour les images (local ONNX hors-ligne ou serveur FastAPI) et **4 modalités** côté serveur avec explicabilité (XAI) :

- **Texte** : TF-IDF (mots 1-2 grammes + caractères 3-5 grammes) + régression logistique (`backend/weights/text_detector/`), avec contributions exactes par mot et par phrase.
- **Image** :
  - **Mode Serveur** : **DINOv2-Large-RINE** (`backend/weights/server_dinov2_l_merged.pt`) + Grad-CAM ViT mi-profondeur + métadonnées EXIF/C2PA/FFT. Fallback automatique sur `mobile_detector_int8.onnx` + occlusion si les poids DINOv2 (1,2 Go) sont absents.
  - **Mode Local (appareil)** : `mobile/assets/models/mobile_detector_int8.onnx` exécuté via `onnxruntime-web` (WASM hors-ligne) ou `onnxruntime-react-native` (Android/iOS natif).
- **Audio** : ResNet-18 sur spectrogrammes Log-Mel 16 kHz / fenêtres de 4 s (`backend/weights/best_audio_model.pth`) + occlusion par demi-seconde et par bande de fréquences avec contre-épreuve.
- **Vidéo** : **YuNet** (détection et alignement des visages) + **GenD CLIP ViT-L/14** (OpenVINO, `backend/weights/gend_head.json`) + occlusion 4×4 avec contre-épreuve.

---

## Structure du projet

```text
audio/
└── 01_exploration_audio_deepfake.py   # Script d'entraînement / évaluation ResNet-18 Log-Mel

backend/
├── main.py                            # API REST stateless (/health, /api/status, /api/text|image|audio|video/analyze, /analyze, /api/analyze)
├── export_onnx.py                     # Export PyTorch -> ONNX
├── requirements.txt
├── scripts/
│   ├── install_video_model.py         # Télécharge YuNet + GenD CLIP ViT-L/14 et exporte en OpenVINO
│   └── evaluate_video.py              # Évalue le modèle vidéo sur des dossiers réel/faux
├── tests/
│   ├── test_text.py                   # Vérifie l'exactitude mathématique des explications texte
│   └── test_explanations.py           # Vérifie les cartes d'occlusion image/audio/vidéo
├── weights/
│   ├── text_detector/                 # Modèle texte FR (modele_tfidf.joblib, config_detector.json, detector.py)
│   ├── gend_head.json                 # Couche finale GenD réentraînée sur DFDC
│   ├── effb0_faces.pt                 # Modèle image léger (export ONNX)
│   ├── server_dinov2_l_merged.pt      # Poids serveur DINOv2-Large (non versionné, >100 Mo)
│   ├── gend_clip_l14.xml/.bin         # Modèle vidéo OpenVINO (installé par script, non versionné)
│   ├── face_detection_yunet.onnx      # Détecteur de visages YuNet (installé par script, non versionné)
│   └── best_audio_model.pth           # Modèle audio ResNet-18 (non versionné)
└── models/
    ├── fusion.py                      # Scoring 3 bandes + format JSON commun (modalite / media_type)
    ├── attribution.py                 # Cartes d'occlusion signées et contre-épreuves
    ├── text_model.py                  # Détection texte + contributions linéaires exactes
    ├── image_model.py                 # DINOv2-Large-RINE + fallback mobile_detector_int8.onnx (occlusion)
    ├── audio_model.py                 # ResNet-18 Log-Mel + occlusion temporelle/fréquentielle
    ├── gend.py                        # Définition PyTorch de GenD CLIP ViT-L/14
    └── video_model.py                 # YuNet + GenD OpenVINO + occlusion 4×4

mobile/                                # Application Expo 52 (React 18 / RN 0.76)
├── App.js                             # Navigation multi-écrans (Accueil, Texte, Média, Historique, Réglages)
├── assets/models/                     # Modèles ONNX embarqués (effb0_faces.onnx, mobile_detector_int8.onnx)
└── src/
    ├── api.js / config.js / analyze.js / storage.js / theme.js
    ├── local/                         # Inférence ONNX locale (web + natif)
    ├── components/                    # Icon, HistoryRow, ResultView, ui
    └── screens/                       # HomeScreen, TextScreen, MediaScreen, HistoryScreen, SettingsScreen
```

---

## Démarrer le backend

```powershell
cd backend
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Installer YuNet + GenD CLIP ViT-L/14 (une fois par machine, ~1,2 Go téléchargé) :
.\.venv\Scripts\python.exe scripts/install_video_model.py
# Lancer l'API :
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Tests unitaires :

```powershell
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

> **Formats audio :** `WAV`, `MP3`, `OGG`, `OPUS` et `FLAC` sont décodés nativement via `soundfile`. Pour `M4A` / `AAC`, installez `ffmpeg`.

---

## Démarrer l'application mobile (Expo 52)

```powershell
cd mobile
npm install
npm run start     # Expo Go / Dev Client
npm run web       # Web (mode Local ONNX hors-ligne disponible)
npm run test      # Test du moteur de scoring local
```
