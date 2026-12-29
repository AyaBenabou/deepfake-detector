# SynthScan — Détecteur de contenus générés par IA (Texte, Image, Audio & Vidéo)

Application mobile **React Native (Expo SDK 58)** à **architecture hybride (Edge AI hors-ligne + API REST FastAPI)** couvrant 4 modalités avec explicabilité intégrée.

Cahier des charges : [`docs/cahier_des_charges.pdf`](docs/cahier_des_charges.pdf)

---

## Architecture hybride (Edge AI vs Serveur FastAPI)

| Modalité | Mode **Local (Edge · hors-ligne)** | Mode **Serveur (API FastAPI)** |
|---|---|---|
| **Texte (FR)** | **TF-IDF JSON + moteur JS pur** (`mobile/assets/models/text_tfidf.json`) — `< 5 ms`, explicabilité exacte par mot/phrase, **fonctionne même dans Expo Go** | TF-IDF + régression logistique (`backend/services/text.py`) |
| **Image** | **`mobile_detector_int8.onnx`** (23 Mo, Student quantifié INT8) via ONNX Runtime *(APK EAS / Web)* | `mobile_detector_int8.onnx` + carte d'occlusion & contre-épreuve (`backend/services/image.py`) |
| **Vidéo** | **Option A** : extraction de 6 frames + scoring par `mobile_detector_int8.onnx` *(APK EAS / Web)* | **YuNet (visages) + GenD CLIP ViT-L/14** OpenVINO + occlusion (`backend/services/video.py`) |
| **Audio** | **Student ONNX INT8** distillé depuis XLS-R 300M (`audio/03_Distill_Audio_Student_ONNX.ipynb` → `audio_student_int8.onnx`) *(APK EAS / Web)* | **Wav2Vec2 XLS-R 300M** (`best_audio_xlsr.pt`, AUC `0,9794` / EER `7,77 %`) + calibration EER + occlusion temps/fréquences (`backend/services/audio.py`) |

> **Compatibilité Expo Go vs APK EAS :**
> - **Dans Expo Go** : tous les écrans, l'historique, le **mode Edge Texte** et les **4 modalités en mode Serveur** fonctionnent immédiatement par QR code.
> - **Dans l'APK (EAS Build)** ou sur **Web** : l'ensemble de l'app **+** l'Edge ONNX hors-ligne pour Image, Vidéo et Audio.

---

## Structure du dépôt

```text
audio/
├── 01_exploration_audio_deepfake.py       # Baseline v1 (ResNet-18 Log-Mel)
├── 02_Train_XLSR_Audio_Deepfake.ipynb     # Entraînement v2 (Wav2Vec2 XLS-R 300M, InTheWild + FR)
├── 03_Distill_Audio_Student_ONNX.ipynb    # Distillation Teacher (XLS-R) -> Student ONNX INT8
├── history_v2.json / metrics_v2.json      # Courbe 10 époques + évaluation standard & MP3
backend/
├── main.py                                # API FastAPI (/api/status, /api/analyze, /api/{modality}/analyze)
├── requirements.txt
├── services/                              # text.py, image.py, audio.py (XLS-R 300M), video.py (YuNet+GenD), attribution.py
├── scripts/                               # export_text_edge.py, install_video_model.py, evaluate_video.py
├── tests/                                 # test_text.py, test_explanations.py
├── models/                                # detecteur AI dans les texte/, gend_head.json, mobile_detector_int8.onnx
└── weights/                               # Poids volumineux (>100 Mo, ignorés par Git) : best_audio_xlsr.pt
mobile/
├── App.js / app.json / eas.json / metro.config.js
├── assets/models/                         # text_tfidf.json (Edge JS), mobile_detector_int8.onnx (Edge ONNX)
└── src/
    ├── api.js / storage.js / theme.js
    ├── edge/                              # textEngine.js, imageEngine.js, videoEngine.js, audioEngine.js, ortRuntime.js
    ├── components/                        # ResultView.js, ui.js, Icon.js, HistoryRow.js, BrandGraphics.js
    └── screens/                           # HomeScreen, TextScreen, MediaScreen, HistoryScreen, SettingsScreen
training/                                  # Notebooks d'entraînement DINOv2-Large & Student Image ONNX
docs/                                      # Cahier des charges, présentations PPTX, texte explicatif audio
```

---

## 1. Lancer le backend FastAPI (mode Serveur — 4 modalités)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# (Optionnel) Télécharger le modèle vidéo YuNet + GenD CLIP ViT-L/14 :
python scripts/install_video_model.py

# Placer best_audio_xlsr.pt dans backend/weights/ (ou backend/models/), puis lancer :
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

* Swagger interactif : <http://127.0.0.1:8000/docs>
* Tests unitaires : `python -m unittest discover -s tests -v`

---

## 2. Lancer l'application mobile

```powershell
cd mobile
npm install
npx expo start
```

* **Test rapide avec Expo Go :** scannez le QR code (Texte Edge hors-ligne + Serveur 4 modalités).
* **Compiler l'APK Android avec Edge ONNX complet (EAS Build) :**
  ```powershell
  npm install -g eas-cli
  eas login
  # Development Build (rechargement Wi-Fi sans recompiler) :
  eas build -p android --profile development
  # APK installable autonome :
  eas build -p android --profile preview
  ```
* **Activer l'Audio Student Edge :** exécutez `audio/03_Distill_Audio_Student_ONNX.ipynb` sur Colab, copiez `audio_student_int8.onnx` dans `mobile/assets/models/`, puis activez le `require(...)` dans `mobile/src/edge/audioModelAsset.js`.
