# SynthScan — Détecteur de deepfakes (Full Local + API Serveur)

Application minimaliste et modulaire à **double mode d'exécution** :
- **Mode Local (par défaut)** : l'application exécute elle-même le modèle `effb0_faces.onnx` directement sur l'appareil (navigateur via `onnxruntime-web` WASM hors-ligne, ou Android/iOS via `onnxruntime-react-native`), avec calcul local du score **et** de la carte de chaleur CAM — **sans aucun serveur**.
- **Mode Serveur (optionnel)** : envoi stateless vers l'API REST FastAPI (`POST /analyze`) pour déporter l'inférence (ou pour les modèles lourds vidéo/audio).

---

## Structure du projet

```text
mobile/
├── App.js                         # Écran unique minimal
├── app.json / metro.config.js     # Config Expo + support assets .onnx + plugin ORT natif
├── assets/models/
│   └── effb0_faces.onnx           # Modèle image embarqué (logits + carte CAM)
├── public/ort/                    # Runtime WASM copié par npm install (100 % hors-ligne)
└── src/
    ├── config.js                  # Mode par défaut ("local") et URL serveur optionnelle
    ├── analyze.js                 # Routeur unique : local (appareil) vs serveur (API)
    ├── api.js                     # Client REST stateless (mode Serveur uniquement)
    ├── local/
    │   ├── index.js               # Dispatcher local (image / stubs vidéo & audio)
    │   ├── scoring.js             # Règle des 3 bandes + format JSON commun
    │   ├── preprocess.js          # Normalisation ImageNet 224×224 + superposition CAM
    │   ├── engine.web.js          # Moteur ONNX navigateur (onnxruntime-web, WASM local)
    │   └── engine.native.js       # Moteur ONNX natif Android/iOS (onnxruntime-react-native)
    └── components/
        ├── ModeBar.js             # Bascule Local (appareil) / Serveur (API)
        ├── MediaPicker.js         # Sélection média + aperçu + lancement
        └── ResultCard.js          # Verdict 3 bandes, score, fiabilité, heatmap et texte

backend/
├── main.py                        # API REST stateless (/health, /analyze, /analyze/{modality})
├── export_onnx.py                 # Convertit weights/effb0_faces.pt -> mobile/assets/models/effb0_faces.onnx
├── requirements.txt
├── weights/effb0_faces.pt
└── models/
    ├── fusion.py                  # Règle des 3 bandes + format JSON commun
    ├── image_model.py             # EfficientNet-B0 + Grad-CAM (actif)
    ├── video_model.py             # Stub prêt à recevoir tes poids vidéo
    └── audio_model.py             # Stub prêt à recevoir tes poids audio
```

---

## 1. Utiliser l'app en Full Local (sans lancer le backend)

```powershell
cd mobile
npm install
```

- **Sur navigateur web (100 % local, hors-ligne)** :
  ```powershell
  npm run web
  ```
  Le mode **Local (appareil)** est sélectionné par défaut : l'image est analysée directement dans le navigateur par `effb0_faces.onnx` (WASM servi localement depuis `public/ort/`). Aucune requête réseau vers un serveur.

- **Générer un `.apk` Android sans Android Studio (EAS Build gratuit)** :
  ```powershell
  npm install -g eas-cli
  cd mobile
  eas login
  eas build -p android --profile preview
  ```
  À la fin du build cloud, Expo affiche un QR code et un lien direct pour installer l'`.apk` sur ton téléphone (inférence 100 % locale avec `onnxruntime-react-native`).

- **Sur Android en local (si Android Studio / SDK est installé)** :
  ```powershell
  npm run android
  ```

---

## 2. Mode Serveur API REST (optionnel)

Si tu veux tester ou héberger le backend FastAPI :

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Puis dans l'app, bascule sur l'onglet **Serveur (API)** et saisis l'URL du serveur (`http://localhost:8000` sur web, IP LAN ou URL distante sur téléphone).

---

## 3. Ré-exporter un nouveau modèle `.pt` vers ONNX

```powershell
cd backend
.\.venv\Scripts\python.exe export_onnx.py
```

Cela régénère `mobile/assets/models/effb0_faces.onnx` (sorties `logits` + `cam` 7×7) et vérifie l'équivalence numérique PyTorch vs ONNX Runtime.
