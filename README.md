# SynthScan — Détecteur de deepfakes multimodal (Image, Vidéo & Audio)

Application minimaliste et modulaire à **double mode d'exécution** :
- **Mode Local (par défaut pour les images)** : l'application exécute `effb0_faces.onnx` directement sur l'appareil (navigateur via `onnxruntime-web` WASM hors-ligne, ou Android/iOS via `onnxruntime-react-native`), avec calcul local du score **et** de la carte de chaleur CAM — **sans aucun serveur**.
- **Mode Serveur (API FastAPI)** : envoi stateless vers l'API REST FastAPI (`POST /analyze`) pour les 3 modalités :
  - **Image** : EfficientNet-B0 (`effb0_faces.pt`) + Grad-CAM
  - **Vidéo** : ensemble EfficientNet-B0 (`efficientnet_b0_best.pt`) + ResNet50 (`resnet50_best.pt`) sur 16 frames OpenCV
  - **Audio** : Wav2Vec2 XLS-R 300M multilingue sur forme d'onde 16 kHz / fenêtres de 4s (`best_audio_xlsr.pt`)

---

## Structure du projet

```text
audio/
├── 01_exploration_audio_deepfake.py   # Baseline v1 (ResNet-18 Log-Mel)
├── 02_Train_XLSR_Audio_Deepfake.ipynb # Entraînement v2 (Wav2Vec2 XLS-R 300M, InTheWild + FR)
├── history_v2.json                    # Historique des 10 époques (AUC / EER)
└── metrics_v2.json                    # Évaluation finale (standard & compressée MP3)

backend/
├── main.py                            # API REST stateless (/health, /api/status, /analyze, /analyze/{modality}, /api/audio|video/analyze)
├── export_onnx.py                     # Convertit weights/effb0_faces.pt -> mobile/assets/models/effb0_faces.onnx
├── requirements.txt
├── weights/
│   ├── effb0_faces.pt                 # Modèle image (EfficientNet-B0 timm, 2 classes)
│   ├── efficientnet_b0_best.pt        # Modèle vidéo #1 (torchvision EfficientNet-B0, 1 logit)
│   ├── resnet50_best.pt               # Modèle vidéo #2 (torchvision ResNet50, 1 logit)
│   └── best_audio_xlsr.pt             # Modèle audio v2 (Wav2Vec2 XLS-R 300M fine-tuné, à placer localement)
└── models/
    ├── fusion.py                      # Règle des 3 bandes + format JSON commun
    ├── image_model.py                 # EfficientNet-B0 + Grad-CAM
    ├── video_model.py                 # Ensemble EfficientNet-B0 + ResNet50 (16 frames OpenCV)
    └── audio_model.py                 # Wav2Vec2 XLS-R 300M 16 kHz + calibration EER + fenêtres de 4s

mobile/
├── App.js                             # Écran unique minimal (image / vidéo / audio)
├── app.json / metro.config.js         # Config Expo + support assets .onnx + plugin ORT natif
├── assets/models/
│   └── effb0_faces.onnx               # Modèle image embarqué (logits + carte CAM)
├── public/ort/                        # Runtime WASM copié par npm install (100 % hors-ligne)
└── src/
    ├── config.js                      # Mode par défaut ("local") et URL serveur
    ├── analyze.js                     # Routeur unique : local (appareil) vs serveur (API)
    ├── api.js                         # Client REST stateless (mode Serveur)
    ├── local/                         # Moteur ONNX embarqué (image)
    └── components/
        ├── ModeBar.js                 # Bascule Local (appareil) / Serveur (API)
        ├── MediaPicker.js             # Sélection média (image / vidéo / audio) + aperçu
        └── ResultCard.js              # Verdict 3 bandes, score, détails par modèle, heatmap et segments
```

---

## 1. Utiliser l'app en Full Local (images, sans serveur)

```powershell
cd mobile
npm install
```

- **Sur navigateur web (100 % local, hors-ligne)** :
  ```powershell
  npm run web
  ```
- **Générer un `.apk` Android sans Android Studio (EAS Build)** :
  ```powershell
  npm install -g eas-cli
  cd mobile
  eas login
  eas build -p android --profile preview
  ```
- **Sur Android en local** :
  ```powershell
  npm run android
  ```

---

## 2. Mode Serveur API REST (Image + Vidéo + Audio)

1. Installe les dépendances Python :
   ```powershell
   cd backend
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Vérifie les checkpoints dans `backend/weights/` :
   - `effb0_faces.pt` (image) — déjà présent
   - `efficientnet_b0_best.pt` et `resnet50_best.pt` (vidéo) — déjà présents
   - `best_audio_xlsr.pt` (audio) — généré par `audio/02_Train_XLSR_Audio_Deepfake.ipynb` (à placer dans `backend/weights/`)
3. Lance le serveur FastAPI :
   ```powershell
   cd backend
   .\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
   ```
4. Dans l'app mobile/web, bascule sur l'onglet **Serveur (API)** et renseigne l'URL (`http://localhost:8000` sur web, IP LAN ou URL distante sur téléphone).

> **Formats audio :** `WAV`, `MP3`, `OGG`, `OPUS` et `FLAC` sont décodés nativement via `soundfile`. Pour `M4A` / `AAC`, installez `ffmpeg` sur le serveur.

---

## 3. Ré-exporter le modèle image `.pt` vers ONNX

```powershell
cd backend
.\.venv\Scripts\python.exe export_onnx.py
```

Cela régénère `mobile/assets/models/effb0_faces.onnx` (sorties `logits` + `cam` 7×7) et vérifie l'équivalence numérique PyTorch vs ONNX Runtime.
