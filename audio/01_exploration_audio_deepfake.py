# -*- coding: utf-8 -*-
"""01_Exploration_Audio_Deepfake.ipynb

Script d'entraînement et d'évaluation du détecteur audio deepfake
(ResNet-18 sur Log-Mel Spectrogramme 16 kHz, 4s).
Sauvegarde le meilleur checkpoint dans ``best_audio_model.pth``
(à placer dans ``backend/weights/best_audio_model.pth`` pour l'inférence API).
"""

# ==========================================
# 1. BIBLIOTHÈQUES STANDARD
# ==========================================
import random
import warnings

warnings.filterwarnings("ignore")  # Masque les avertissements mineurs de librosa

# ==========================================
# 2. DATA SCIENCE & VISUALISATION
# ==========================================
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from tqdm.auto import tqdm

# ==========================================
# 3. AUDIO & DEEP LEARNING (PYTORCH)
# ==========================================
import torch
import torch.nn as nn
import torchaudio.transforms as T
import torchvision.models as models
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

# ==========================================
# 4. CONFIGURATION GLOBALE & REPRODUCTIBILITÉ
# ==========================================
SEED = 42
TARGET_SR = 16000
DURATION_SEC = 4
MAX_SAMPLES = TARGET_SR * DURATION_SEC  # 64 000 échantillons
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepfakeAudioDataset(Dataset):
    def __init__(self, hf_dataset, is_train=True):
        self.dataset = hf_dataset
        self.is_train = is_train

        # Resampler 44100 Hz -> 16000 Hz
        self.resampler = T.Resample(orig_freq=44100, new_freq=TARGET_SR)

        # Extracteur de Mel-Spectrogramme
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=TARGET_SR,
            n_fft=1024,
            hop_length=512,
            n_mels=128,
        )
        self.amplitude_to_db = T.AmplitudeToDB()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        waveform = torch.tensor(item["audio"]["array"], dtype=torch.float32)
        sr = item["audio"]["sampling_rate"]
        label = torch.tensor(item["label"], dtype=torch.float32)

        # 1. Passage en Mono si l'audio est en Stéréo
        if waveform.ndim > 1:
            waveform = torch.mean(waveform, dim=0)

        # 2. Rééchantillonnage à 16 kHz si nécessaire
        if sr != TARGET_SR:
            resampler = T.Resample(orig_freq=sr, new_freq=TARGET_SR)
            waveform = resampler(waveform)

        # 3. Découpage ou remplissage (Padding) à exactement 4 secondes
        if waveform.shape[0] > MAX_SAMPLES:
            if self.is_train:
                start = random.randint(0, waveform.shape[0] - MAX_SAMPLES)
                waveform = waveform[start : start + MAX_SAMPLES]
            else:
                waveform = waveform[:MAX_SAMPLES]
        else:
            pad_amount = MAX_SAMPLES - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))

        # 4. Data Augmentation légère (bruit blanc simulé pour la robustesse mobile)
        if self.is_train and random.random() < 0.3:
            noise = torch.randn_like(waveform) * 0.005
            waveform = waveform + noise

        # 5. Conversion en Log-Mel Spectrogramme -> Image 2D [1, 128, 126]
        spec = self.mel_spectrogram(waveform)
        log_spec = self.amplitude_to_db(spec)

        # Normalisation (moyenne 0, écart-type 1)
        log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)

        # Ajout de la dimension du canal (1 canal en niveaux de gris)
        log_spec = log_spec.unsqueeze(0)

        return log_spec, label


class AudioDeepfakeDetector(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet18(weights=weights)

        # 1. Adapter l'entrée : 1 canal (spectrogramme) au lieu de 3 (RGB)
        self.resnet.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        # 2. Adapter la sortie : Classification binaire (Real vs Fake)
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 1),
        )

    def forward(self, x):
        return self.resnet(x).squeeze(1)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"Environnement prêt ! Matériel utilisé : {DEVICE}")

    model = AudioDeepfakeDetector(pretrained=True).to(DEVICE)

    print("Chargement du dataset depuis HuggingFace...")
    raw_dataset = load_dataset("garystafford/deepfake-audio-detection", split="train")
    print(f"Nombre total d'échantillons disponibles : {len(raw_dataset)}")

    raw_dataset = raw_dataset.shuffle(seed=SEED)
    split_data = raw_dataset.train_test_split(test_size=0.2, seed=SEED)

    train_ds = DeepfakeAudioDataset(split_data["train"], is_train=True)
    val_ds = DeepfakeAudioDataset(split_data["test"], is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"Train : {len(train_ds)} audios | Validation : {len(val_ds)} audios")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    best_val_auc = 0.0
    best_epoch = 1
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": []}

    print("Démarrage de l'entraînement sur", DEVICE)
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Époque {epoch + 1}/{EPOCHS} [Train]")
        for specs, labels in loop:
            specs, labels = specs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(specs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_train_loss = running_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for specs, labels in val_loader:
                specs, labels = specs.to(DEVICE), labels.to(DEVICE)
                outputs = model(specs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                probs = torch.sigmoid(outputs)
                all_preds.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        preds_binary = [1 if p >= 0.5 else 0 for p in all_preds]

        val_acc = accuracy_score(all_labels, preds_binary)
        val_auc = roc_auc_score(all_labels, all_preds)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        print(f"\nRésumé Époque {epoch + 1}/{EPOCHS} :")
        print(f"   Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"   Val Accuracy: {val_acc * 100:.2f}% | Val AUC-ROC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), "best_audio_model.pth")
            print("   Nouveau meilleur modèle sauvegardé ('best_audio_model.pth') !")
        print("-" * 50)

    print(f"Entraînement terminé ! Meilleur score AUC-ROC : {best_val_auc:.4f}")

    model.load_state_dict(torch.load("best_audio_model.pth", map_location=DEVICE, weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for specs, labels in val_loader:
            specs = specs.to(DEVICE)
            probs = torch.sigmoid(model(specs))
            all_preds.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    preds_binary = [1 if p >= 0.5 else 0 for p in all_preds]
    print("=== RAPPORT DE CLASSIFICATION (VALIDATION) ===")
    print(classification_report(all_labels, preds_binary, target_names=["Real (0)", "Fake (1)"]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, EPOCHS + 1)
    axes[0].plot(epochs_range, history["train_loss"], "o-", label="Train Loss")
    axes[0].plot(epochs_range, history["val_loss"], "s-", label="Validation Loss")
    axes[0].axvline(x=best_epoch, color="green", linestyle="--", label=f"Meilleur modèle (Époque {best_epoch})")
    axes[0].set_title("Courbes d'apprentissage (Loss)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    cm = confusion_matrix(all_labels, preds_binary)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Prédit Real", "Prédit Fake"],
        yticklabels=["Vrai Real", "Vrai Fake"],
        ax=axes[1],
    )
    axes[1].set_title("Matrice de Confusion (Validation)")

    plt.tight_layout()
    plt.savefig("evaluation_modele_audio.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
