# -*- coding: utf-8 -*-
"""02_Train_XLSR_Audio_Deepfake.py — Modèle Audio v2 (Google Colab T4 GPU).

Améliorations par rapport à la baseline v1 (ResNet-18 Log-Mel sur 1 866 clips) :
1. Backbone audio auto-supervisé multilingue : facebook/wav2vec2-xls-r-300m
   (pré-entraîné sur 436 000 h de parole dans 128 langues dont le français).
2. Dataset réaliste : mueller91/In-The-Wild (~38 h, 58 personnalités) avec
   découpage STRICT par locuteur (GroupShuffleSplit, zéro fuite de voix).
3. Équilibrage français optionnel : voix réelles (Google FLEURS fr_fr) +
   voix synthétiques françaises générées en proportion égale (edge-tts).
4. Data Augmentation réaliste et SYMÉTRIQUE (Real & Fake) :
   - ré-encodage MP3 bas débit (32-96 kbps via ffmpeg),
   - filtrage passe-bas bande téléphonique / mobile (3.4-7.5 kHz),
   - bruit ambiant + réverbération légère + variation de gain.
5. Métriques rigoureuses : AUC-ROC, EER (Equal Error Rate), F1-score, et
   évaluation dédiée sur audios compressés.

Installation sur Google Colab (cellule 1) :
    !pip install -q transformers datasets accelerate soundfile librosa scipy scikit-learn edge-tts nest_asyncio
"""

# %% [1] IMPORTS & CONFIGURATION GLOBALE
from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import warnings

import librosa
import numpy as np
import scipy.signal
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Matériel utilisé : {DEVICE}")

# Hyperparamètres principaux (ajustés pour tourner confortablement sur Colab T4 15 Go)
BACKBONE_NAME = "facebook/wav2vec2-xls-r-300m"
TARGET_SR = 16000
DURATION_SEC = 4
MAX_SAMPLES = TARGET_SR * DURATION_SEC  # 64 000 échantillons

# Pour un entraînement rapide sur Colab T4 (~15-25 min) :
# - On plafonne le nombre d'exemples par classe si besoin (None = tout le dataset).
MAX_SAMPLES_PER_CLASS_ITW = 4000  # 4000 Real + 4000 Fake de In-The-Wild
ADD_FRENCH_DATA = True            # Ajoute un sous-ensemble équilibré FR (Real + Fake)
FRENCH_SAMPLES_PER_CLASS = 400    # 400 Real (FLEURS fr_fr) + 400 Fake (edge-tts FR)

N_UNFREEZE_LAYERS = 4             # On dégèle seulement les 4 dernières couches Transformer
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 4              # Batch effectif = 32
EPOCHS = 5
LR_BACKBONE = 1e-5
LR_HEAD = 3e-4
WEIGHT_DECAY = 1e-2

OUTPUT_DIR = Path("audio_v2_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = OUTPUT_DIR / "best_audio_xlsr.pt"


# %% [2] CHARGEMENT DE IN-THE-WILD + SPLIT STRICT PAR LOCUTEUR
from datasets import Audio, load_dataset


def normalize_binary_label(raw_label, label_names: list[str] | None = None) -> int:
    """Convertit n'importe quelle convention vers : 0 = Real (bona-fide), 1 = Fake (spoof)."""
    if isinstance(raw_label, str):
        text = raw_label.strip().lower()
    elif label_names is not None and isinstance(raw_label, int):
        text = label_names[raw_label].strip().lower()
    else:
        return int(raw_label)

    if any(tok in text for tok in ("spoof", "fake", "ai", "synth", "generated")):
        return 1
    if any(tok in text for tok in ("bona", "real", "genuine", "human", "authentic")):
        return 0
    raise ValueError(f"Label inconnu : {raw_label!r} (text={text!r})")


def load_in_the_wild_records(max_per_class: int | None = None) -> list[dict]:
    """Charge mueller91/In-The-Wild sous forme de liste homogène {array, sr, label, speaker, source}."""
    print("Chargement de mueller91/In-The-Wild...")
    ds = load_dataset("mueller91/In-The-Wild", split="train")
    print("Colonnes détectées :", ds.column_names)

    # S'assure que les audios sont décodés à 16 kHz
    if "audio" in ds.column_names:
        ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))

    label_names = None
    if "label" in ds.features and hasattr(ds.features["label"], "names"):
        label_names = list(ds.features["label"].names)
        print("Classes HF :", label_names)

    speaker_col = next((c for c in ("speaker", "speaker_id", "person", "name") if c in ds.column_names), None)
    if speaker_col is None:
        raise RuntimeError(f"Impossible de trouver la colonne locuteur dans {ds.column_names}.")

    # Sélection équilibrée tout en préservant la diversité des locuteurs
    indices = list(range(len(ds)))
    rng = random.Random(SEED)
    rng.shuffle(indices)

    counts = {0: 0, 1: 0}
    records: list[dict] = []
    for idx in tqdm(indices, desc="Indexation In-The-Wild"):
        row = ds[idx]
        label = normalize_binary_label(row["label"], label_names)
        if max_per_class is not None and counts[label] >= max_per_class:
            if counts[0] >= max_per_class and counts[1] >= max_per_class:
                break
            continue

        records.append(
            {
                "dataset": "in_the_wild",
                "hf_row": row,
                "path": None,
                "label": label,
                "speaker": f"itw_{row[speaker_col]}",
            }
        )
        counts[label] += 1

    print(f"In-The-Wild retenu : {counts[0]} Real | {counts[1]} Fake | "
          f"{len({r['speaker'] for r in records})} locuteurs")
    return records


# %% [3] AJOUT OPTIONNEL D'UN SOUS-ENSEMBLE FRANÇAIS ÉQUILIBRÉ (REAL + FAKE)
FRENCH_VOICES = [
    "fr-FR-HenriNeural",
    "fr-FR-DeniseNeural",
    "fr-FR-EloiseNeural",
    "fr-FR-RemyMultilingualNeural",
    "fr-FR-VivienneMultilingualNeural",
    "fr-CA-AntoineNeural",
    "fr-CA-SylvieNeural",
    "fr-BE-CharlineNeural",
]


async def _synthesize_edge_tts(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_mp3))


def load_french_balanced_records(n_per_class: int) -> list[dict]:
    """Construit n_per_class vrais audios FR (FLEURS) + n_per_class faux audios FR (edge-tts).

    IMPORTANT : toujours ajouter Real ET Fake en français en proportions égales
    pour que le modèle ne crée pas de raccourci "français = toujours réel".
    """
    print(f"Chargement de {n_per_class} audios réels FR depuis google/fleurs (fr_fr)...")
    fleurs = load_dataset("google/fleurs", "fr_fr", split="train", trust_remote_code=True)
    fleurs = fleurs.cast_column("audio", Audio(sampling_rate=TARGET_SR))

    rng = random.Random(SEED)
    indices = list(range(len(fleurs)))
    rng.shuffle(indices)

    real_records: list[dict] = []
    texts_for_tts: list[tuple[str, str]] = []  # (transcription, speaker_group)

    for idx in indices:
        if len(real_records) >= n_per_class:
            break
        row = fleurs[idx]
        text = (row.get("transcription") or row.get("raw_transcription") or "").strip()
        if len(text) < 25:
            continue
        spk = f"fr_real_{row.get('id', idx)}"
        real_records.append(
            {
                "dataset": "fleurs_fr",
                "hf_row": row,
                "path": None,
                "label": 0,  # Real
                "speaker": spk,
            }
        )
        texts_for_tts.append((text, spk))

    tts_dir = OUTPUT_DIR / "fr_tts_cache"
    tts_dir.mkdir(parents=True, exist_ok=True)
    fake_records: list[dict] = []

    print(f"Génération de {len(texts_for_tts)} audios synthétiques FR (edge-tts)...")
    loop = asyncio.get_event_loop()

    for i, (text, _) in enumerate(tqdm(texts_for_tts, desc="Synthèse FR (Fake)")):
        voice = FRENCH_VOICES[i % len(FRENCH_VOICES)]
        mp3_path = tts_dir / f"fr_fake_{i:04d}_{voice}.mp3"
        if not mp3_path.is_file():
            try:
                loop.run_until_complete(_synthesize_edge_tts(text, voice, mp3_path))
            except RuntimeError:
                # Si Colab exécute déjà une boucle asyncio (Jupyter)
                import nest_asyncio

                nest_asyncio.apply()
                loop.run_until_complete(_synthesize_edge_tts(text, voice, mp3_path))
            except Exception as exc:
                print(f"Synthèse ignorée ({i}) : {exc}")
                continue

        fake_records.append(
            {
                "dataset": "edge_tts_fr",
                "hf_row": None,
                "path": str(mp3_path),
                "label": 1,  # Fake
                "speaker": f"fr_fake_{voice}",
            }
        )

    n = min(len(real_records), len(fake_records))
    print(f"Sous-ensemble français équilibré prêt : {n} Real | {n} Fake")
    return real_records[:n] + fake_records[:n]


# %% [4] DATA AUGMENTATION RÉALISTE & SYMÉTRIQUE (MOBILE / CODEC / MICRO)
def _apply_lowpass_telephony(waveform: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Simule une coupure haute fréquence (appel 3.4 kHz, WhatsApp/MP3 6-7.5 kHz)."""
    cutoff = random.uniform(3400.0, 7500.0)
    sos = scipy.signal.butter(4, cutoff, btype="low", fs=sr, output="sos")
    return scipy.signal.sosfiltfilt(sos, waveform).astype(np.float32)


def _apply_mp3_codec(waveform: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Simule une vraie compression destructrice MP3 bas débit via ffmpeg (si installé)."""
    bitrate = random.choice(["32k", "48k", "64k", "96k"])
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_in:
        in_path = wav_in.name
    out_mp3 = in_path.replace(".wav", ".mp3")
    out_wav = in_path.replace(".wav", "_dec.wav")
    try:
        sf.write(in_path, waveform, sr)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", in_path, "-b:a", bitrate, out_mp3],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", out_mp3, "-ar", str(sr), "-ac", "1", out_wav],
            check=True,
        )
        decoded, _ = sf.read(out_wav, dtype="float32")
        return np.asarray(decoded, dtype=np.float32)
    except Exception:
        # Si ffmpeg est indisponible, repli sur le filtre passe-bas
        return _apply_lowpass_telephony(waveform, sr)
    finally:
        for p in (in_path, out_mp3, out_wav):
            if os.path.exists(p):
                os.remove(p)


def _apply_room_reverb(waveform: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Simule une réverbération légère de pièce (micro smartphone)."""
    rt60 = random.uniform(0.08, 0.25)
    rir_len = int(sr * rt60)
    t = np.linspace(0, rt60, rir_len, dtype=np.float32)
    rir = np.random.randn(rir_len).astype(np.float32) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir**2) + 1e-8)
    wet = scipy.signal.fftconvolve(waveform, rir, mode="full")[: len(waveform)]
    mix = random.uniform(0.15, 0.4)
    return ((1.0 - mix) * waveform + mix * wet).astype(np.float32)


def _apply_ambient_noise(waveform: np.ndarray) -> np.ndarray:
    """Ajoute un bruit ambiant (blanc ou rose) avec SNR réaliste entre 10 et 30 dB."""
    snr_db = random.uniform(10.0, 30.0)
    sig_power = float(np.mean(waveform**2)) + 1e-10
    noise = np.random.randn(len(waveform)).astype(np.float32)
    # 50 % du temps : filtre le bruit pour imiter un bruit ambiant grave (bruit rose)
    if random.random() < 0.5:
        sos = scipy.signal.butter(2, 1500.0, btype="low", fs=TARGET_SR, output="sos")
        noise = scipy.signal.sosfiltfilt(sos, noise).astype(np.float32)
    noise_power = float(np.mean(noise**2)) + 1e-10
    scale = np.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    return (waveform + scale * noise).astype(np.float32)


def augment_mobile_audio(waveform: np.ndarray) -> np.ndarray:
    """Chaîne d'augmentation symétrique (appliquée de la même façon à Real et Fake)."""
    # 1. Variation aléatoire de gain (-12 dB à +6 dB)
    if random.random() < 0.7:
        gain_db = random.uniform(-12.0, 6.0)
        waveform = waveform * (10.0 ** (gain_db / 20.0))

    # 2. Compression codec MP3 ou coupure bande téléphonique
    r = random.random()
    if r < 0.30:
        waveform = _apply_mp3_codec(waveform, TARGET_SR)
    elif r < 0.55:
        waveform = _apply_lowpass_telephony(waveform, TARGET_SR)

    # 3. Réverbération de pièce (micro téléphone)
    if random.random() < 0.30:
        waveform = _apply_room_reverb(waveform, TARGET_SR)

    # 4. Bruit ambiant réaliste
    if random.random() < 0.45:
        waveform = _apply_ambient_noise(waveform)

    return np.clip(waveform, -1.0, 1.0).astype(np.float32)


# %% [5] DATASET PYTORCH
class DeepfakeWaveformDataset(Dataset):
    def __init__(self, records: list[dict], is_train: bool = True, force_compress: bool = False):
        self.records = records
        self.is_train = is_train
        self.force_compress = force_compress

    def __len__(self) -> int:
        return len(self.records)

    def _load_audio(self, rec: dict) -> np.ndarray:
        if rec["path"] is not None:
            wav, _ = librosa.load(rec["path"], sr=TARGET_SR, mono=True)
            return np.asarray(wav, dtype=np.float32)

        audio_obj = rec["hf_row"]["audio"]
        wav = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
        if wav.ndim > 1:
            wav = wav.mean(axis=0)
        if sr != TARGET_SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
        return wav

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        wav = self._load_audio(rec)

        # Découpage ou padding à 4 secondes (64 000 échantillons)
        if len(wav) > MAX_SAMPLES:
            start = random.randint(0, len(wav) - MAX_SAMPLES) if self.is_train else 0
            wav = wav[start : start + MAX_SAMPLES]
        elif len(wav) < MAX_SAMPLES:
            wav = np.pad(wav, (0, MAX_SAMPLES - len(wav)), mode="constant")

        if self.is_train:
            wav = augment_mobile_audio(wav)
        elif self.force_compress:
            wav = _apply_mp3_codec(wav, TARGET_SR)
            if len(wav) >= MAX_SAMPLES:
                wav = wav[:MAX_SAMPLES]
            else:
                wav = np.pad(wav, (0, MAX_SAMPLES - len(wav)), mode="constant")

        # Normalisation waveform standard attendue par Wav2Vec2 / XLS-R (zéro moyenne, variance 1)
        wav = (wav - wav.mean()) / (wav.std() + 1e-6)
        return torch.from_numpy(wav.astype(np.float32)), torch.tensor(rec["label"], dtype=torch.float32)


# %% [6] ARCHITECTURE : XLS-R 300M + POOLING STATISTIQUE + TÊTE BINAIRE
class XLSRDeepfakeDetector(nn.Module):
    """Encodeur XLS-R 300M multilingue + pooling (mean + std) + classifieur binaire."""

    def __init__(self, backbone_name: str = BACKBONE_NAME, n_unfreeze_layers: int = N_UNFREEZE_LAYERS):
        super().__init__()
        config = AutoConfig.from_pretrained(backbone_name)
        config.mask_time_prob = 0.0  # Pas de SpecAugment interne pendant le fine-tuning
        self.backbone = AutoModel.from_pretrained(backbone_name, config=config)

        # 1. Geler le CNN d'extraction de features + les premières couches Transformer
        for param in self.backbone.parameters():
            param.requires_grad = False

        # 2. Dégeler uniquement les N dernières couches Transformer pour adapter au deepfake
        if n_unfreeze_layers > 0:
            for layer in self.backbone.encoder.layers[-n_unfreeze_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            if hasattr(self.backbone.encoder, "layer_norm"):
                for param in self.backbone.encoder.layer_norm.parameters():
                    param.requires_grad = True

        hidden_size = config.hidden_size  # 1024 pour XLS-R 300M
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(waveforms).last_hidden_state  # [B, T, 1024]
        mean_pool = hidden.mean(dim=1)
        std_pool = hidden.std(dim=1).clamp(min=1e-6)
        pooled = torch.cat([mean_pool, std_pool], dim=1)    # [B, 2048]
        return self.head(pooled).squeeze(1)


# %% [7] MÉTRIQUE EER (EQUAL ERROR RATE) & BOUCLE D'ÉVALUATION
def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Calcule l'Equal Error Rate (EER) et le seuil associé (métrique standard ASVspoof)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thresholds[idx])


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> dict:
    model.eval()
    total_loss = 0.0
    all_probs: list[float] = []
    all_labels: list[float] = []

    for wavs, labels in tqdm(loader, desc="Évaluation", leave=False):
        wavs, labels = wavs.to(DEVICE), labels.to(DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
            logits = model(wavs)
            loss = criterion(logits, labels)
        total_loss += loss.item()
        all_probs.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    y_true = np.array(all_labels)
    y_probs = np.array(all_probs)
    y_pred = (y_probs >= 0.5).astype(int)

    auc = float(roc_auc_score(y_true, y_probs))
    eer, eer_thresh = compute_eer(y_true, y_probs)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred))
    return {
        "loss": total_loss / max(1, len(loader)),
        "auc": auc,
        "eer": eer,
        "eer_threshold": eer_thresh,
        "acc": acc,
        "f1": f1,
        "y_true": y_true,
        "y_probs": y_probs,
    }


# %% [8] ENTRAÎNEMENT COMPLET
def main() -> None:
    records = load_in_the_wild_records(max_per_class=MAX_SAMPLES_PER_CLASS_ITW)
    if ADD_FRENCH_DATA:
        records.extend(load_french_balanced_records(FRENCH_SAMPLES_PER_CLASS))

    # Split STRICTEMENT par locuteur (aucune voix commune entre Train et Validation)
    speakers = np.array([r["speaker"] for r in records])
    labels = np.array([r["label"] for r in records])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, val_idx = next(splitter.split(records, labels, groups=speakers))

    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]

    train_speakers = {r["speaker"] for r in train_records}
    val_speakers = {r["speaker"] for r in val_records}
    assert train_speakers.isdisjoint(val_speakers), "Fuite de locuteurs détectée !"

    print(
        f"\nSplit speaker-disjoint validé :\n"
        f"  Train : {len(train_records)} clips ({len(train_speakers)} locuteurs) | "
        f"Fake={sum(r['label'] for r in train_records)}\n"
        f"  Val   : {len(val_records)} clips ({len(val_speakers)} locuteurs) | "
        f"Fake={sum(r['label'] for r in val_records)}\n"
    )

    train_ds = DeepfakeWaveformDataset(train_records, is_train=True)
    val_ds = DeepfakeWaveformDataset(val_records, is_train=False)
    val_compressed_ds = DeepfakeWaveformDataset(val_records, is_train=False, force_compress=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    val_comp_loader = DataLoader(val_compressed_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = XLSRDeepfakeDetector(BACKBONE_NAME, N_UNFREEZE_LAYERS).to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Paramètres entraînables : {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")

    # Taux d'apprentissage différentiel : lent sur le backbone, plus rapide sur la tête
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": LR_BACKBONE},
            {"params": head_params, "lr": LR_HEAD},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(device=DEVICE.type, enabled=(DEVICE.type == "cuda"))

    best_eer = 1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        loop = tqdm(train_loader, desc=f"Époque {epoch}/{EPOCHS} [Train]")
        for step, (wavs, y) in enumerate(loop, start=1):
            wavs, y = wavs.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                logits = model(wavs)
                loss = criterion(logits, y) / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()
            running_loss += loss.item() * GRAD_ACCUM_STEPS

            if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loop.set_postfix(loss=f"{loss.item() * GRAD_ACCUM_STEPS:.4f}")

        scheduler.step()
        val_metrics = evaluate(model, val_loader, criterion)
        print(
            f"\nÉpoque {epoch}/{EPOCHS} | Train Loss: {running_loss / len(train_loader):.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | AUC: {val_metrics['auc']:.4f} | "
            f"EER: {val_metrics['eer'] * 100:.2f}% | Acc: {val_metrics['acc'] * 100:.2f}% | "
            f"F1: {val_metrics['f1']:.4f}"
        )

        # On sauvegarde le modèle avec le plus faible EER (meilleur compromis faux positifs / faux négatifs)
        if val_metrics["eer"] < best_eer:
            best_eer = val_metrics["eer"]
            # Sauvegarde légère : uniquement les tenseurs entraînables + métadonnées
            trainable_state = {
                k: v.cpu() for k, v in model.state_dict().items()
                if any(k.startswith(p) for p in ("head.",)) or
                any(k == n for n, param in model.named_parameters() if param.requires_grad)
            }
            torch.save(
                {
                    "backbone_name": BACKBONE_NAME,
                    "n_unfreeze_layers": N_UNFREEZE_LAYERS,
                    "target_sr": TARGET_SR,
                    "duration_sec": DURATION_SEC,
                    "val_eer": val_metrics["eer"],
                    "val_auc": val_metrics["auc"],
                    "recommended_threshold": val_metrics["eer_threshold"],
                    "trainable_state_dict": trainable_state,
                },
                CHECKPOINT_PATH,
            )
            print(f"  💾 Nouveau meilleur modèle sauvegardé ({CHECKPOINT_PATH}) — EER = {best_eer * 100:.2f}%")

    # Évaluation finale : locuteurs inconnus (standard vs compressé MP3)
    print("\n=== ÉVALUATION FINALE (LOCUTEURS JAMAIS VUS) ===")
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["trainable_state_dict"], strict=False)

    clean_eval = evaluate(model, val_loader, criterion)
    comp_eval = evaluate(model, val_comp_loader, criterion)

    print("\n--- Validation standard ---")
    print(f"AUC: {clean_eval['auc']:.4f} | EER: {clean_eval['eer'] * 100:.2f}% | F1: {clean_eval['f1']:.4f}")
    print(classification_report(clean_eval["y_true"], (clean_eval["y_probs"] >= 0.5).astype(int), target_names=["Real (0)", "Fake (1)"]))
    print("Matrice de confusion :\n", confusion_matrix(clean_eval["y_true"], (clean_eval["y_probs"] >= 0.5).astype(int)))

    print("\n--- Validation dégradée (compression MP3 32-96 kbps) ---")
    print(f"AUC: {comp_eval['auc']:.4f} | EER: {comp_eval['eer'] * 100:.2f}% | F1: {comp_eval['f1']:.4f}")

    summary = {
        "backbone": BACKBONE_NAME,
        "val_clean": {k: clean_eval[k] for k in ("auc", "eer", "acc", "f1", "eer_threshold")},
        "val_mp3_compressed": {k: comp_eval[k] for k in ("auc", "eer", "acc", "f1")},
    }
    (OUTPUT_DIR / "metrics_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nMétriques enregistrées dans {OUTPUT_DIR / 'metrics_v2.json'}")


if __name__ == "__main__":
    main()
