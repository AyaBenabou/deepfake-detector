import React, { useEffect, useRef, useState } from "react";
import { Image, Pressable, StyleSheet, Text, View } from "react-native";
import * as DocumentPicker from "expo-document-picker";

import { detectMediaType } from "../api";
import { analyzeMediaLocalOrServer } from "../analyze";
import { Icon } from "../components/Icon";
import { ResultView } from "../components/ResultView";
import { Badge, Button, Card, ErrorBanner, LoadingCard, ModuleIntro, Segmented } from "../components/ui";
import { colors, space, type } from "../theme";

const MEDIA_HEADINGS = { image: "Analyser une image", audio: "Analyser un audio", video: "Analyser une vidéo" };
const TYPE_LABELS = { image: "Image", audio: "Audio", video: "Vidéo" };
const MODULE_STYLES = {
  image: { label: "02 / ANALYSE D’IMAGE", color: colors.human, tint: colors.humanSoft },
  audio: { label: "03 / ANALYSE AUDIO", color: colors.uncertain, tint: colors.uncertainSoft },
  video: { label: "04 / ANALYSE VIDÉO", color: colors.accent, tint: colors.accentSoft },
};

function formatFileSize(bytes) {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

export function MediaScreen({ apiUrl, mode, onChangeMode, status, mediaType, onNavigate, onResult, scrollToTop }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const requestId = useRef(0);

  const mediaTitle = mediaType ? MEDIA_HEADINGS[mediaType] : "Image, audio et vidéo";
  const mediaDescription = mediaType
    ? `Choisissez un fichier ${TYPE_LABELS[mediaType].toLowerCase()} à vérifier.`
    : "Le modèle adapté est choisi selon le fichier importé.";
  const moduleStyle = mediaType
    ? { ...MODULE_STYLES[mediaType], icon: mediaType }
    : { label: "02–04 / ANALYSE MULTIMÉDIA", color: colors.accent, tint: colors.accentSoft, icon: "media" };

  useEffect(() => {
    requestId.current += 1;
    setLoading(false);
    setSelectedFile(null);
    setResult(null);
    setError("");
  }, [mediaType]);

  const effectiveMediaType = selectedFile?.mediaType || mediaType;
  const showModeToggle = !mediaType || mediaType === "image" || selectedFile?.mediaType === "image";
  const isLocalImage = mode === "local" && selectedFile?.mediaType === "image";
  const needsServer = mode === "local" && !!effectiveMediaType && effectiveMediaType !== "image";
  const unavailable = mode === "server" && !!selectedFile && status?.[`${selectedFile.mediaType}_ready`] === false;

  async function handlePickFile() {
    setError("");
    try {
      const picked = await DocumentPicker.getDocumentAsync({
        type: mediaType ? [`${mediaType}/*`] : ["image/*", "audio/*", "video/*"],
        copyToCacheDirectory: true,
        multiple: false,
        base64: false,
      });
      if (picked.canceled || !picked.assets?.length) return;

      const asset = picked.assets[0];
      const detectedMediaType = detectMediaType(asset.name, asset.mimeType);
      if (detectedMediaType === "unknown") {
        setError("Format non supporté. Choisissez une image (JPG, JPEG, PNG, WEBP, BMP), un audio (WAV, MP3, OGG, OPUS, FLAC, M4A, AAC) ou une vidéo (MP4, MOV, AVI).");
        return;
      }
      setSelectedFile({ ...asset, mediaType: detectedMediaType });
    } catch (err) {
      setError(`Erreur lors de la sélection du fichier : ${err.message}`);
    }
  }

  async function handleAnalyze() {
    if (!selectedFile || loading) return;
    const request = ++requestId.current;
    setError("");
    setLoading(true);
    try {
      const data = await analyzeMediaLocalOrServer({ mode, apiUrl, file: selectedFile });
      if (request !== requestId.current) return;
      setResult(data);
      if (!data.stub) {
        onResult(selectedFile.name || "Média", data);
      }
      scrollToTop();
    } catch (err) {
      if (request !== requestId.current) return;
      setError(err.message || "L'analyse a échoué.");
    } finally {
      if (request === requestId.current) setLoading(false);
    }
  }

  function handleReset() {
    setSelectedFile(null);
    setResult(null);
    setError("");
    scrollToTop();
  }

  if (result) {
    return (
      <>
        <ResultView result={result} />
        {result.stub && (
          <Button
            title="Basculer vers Serveur (API)"
            variant="secondary"
            onPress={() => {
              onChangeMode("server");
              setResult(null);
            }}
          />
        )}
        <Button title="Analyser un autre fichier" icon="search" onPress={handleReset} />
      </>
    );
  }

  return (
    <>
      <ModuleIntro
        label={moduleStyle.label}
        title={mediaTitle}
        body={mediaDescription}
        icon={moduleStyle.icon}
        color={moduleStyle.color}
        tint={moduleStyle.tint}
      />
      {mediaType && (
        <Pressable accessibilityRole="button" onPress={() => onNavigate("media")} style={styles.allMediaLink}>
          <Icon name="media" color={colors.accent} size={16} />
          <Text style={styles.allMediaText}>Tous les médias</Text>
        </Pressable>
      )}
      {showModeToggle && (
        <Segmented
          value={mode}
          onChange={(nextMode) => {
            onChangeMode(nextMode);
            setError("");
          }}
          options={[
            { value: "local", label: "Local (ONNX)" },
            { value: "server", label: "Serveur (API)" },
          ]}
        />
      )}
      <Card>
        {selectedFile ? (
          <View style={styles.selectedFile}>
            {selectedFile.mediaType === "image" && selectedFile.uri ? (
              <Image source={{ uri: selectedFile.uri }} style={styles.previewImage} resizeMode="cover" />
            ) : (
              <View style={styles.mediaFileIcon}>
                <Icon name={selectedFile.mediaType} color={colors.accent} size={24} />
              </View>
            )}
            <View style={styles.fileDetails}>
              <Badge label={TYPE_LABELS[selectedFile.mediaType]} />
              <Text style={type.heading} numberOfLines={2}>
                {selectedFile.name}
              </Text>
              {!!selectedFile.size && <Text style={type.small}>{formatFileSize(selectedFile.size)}</Text>}
            </View>
          </View>
        ) : (
          <View style={[styles.file, styles.dropZone]}>
            <View style={styles.dropIcon}>
              <Icon name="folder" color={colors.accent} size={22} />
            </View>
            <Text style={type.heading}>Aucun fichier choisi</Text>
            <Text style={type.small}>Image : JPG, PNG, WEBP, BMP (20 Mo maximum)</Text>
            <Text style={type.small}>Audio : WAV, MP3, OGG, OPUS, FLAC, M4A, AAC (50 Mo maximum)</Text>
            <Text style={type.small}>Vidéo : MP4, MOV, AVI (500 Mo maximum)</Text>
          </View>
        )}
        {isLocalImage && (
          <Text style={type.small}>Exécution locale ONNX sur l’appareil (fonctionne sans serveur).</Text>
        )}
        {needsServer && (
          <Text style={[type.small, { color: colors.uncertain }]}>
            L’analyse {TYPE_LABELS[effectiveMediaType].toLowerCase()} nécessite le serveur API. Basculez en mode « Serveur (API) ».
          </Text>
        )}
        {unavailable && (
          <Text style={[type.small, { color: colors.uncertain }]}>
            Le modèle {TYPE_LABELS[selectedFile.mediaType].toLowerCase()} n’est pas installé sur ce serveur :
            l’analyse échouera tant qu’il manque.
          </Text>
        )}
        <ErrorBanner message={error} onRetry={selectedFile ? handleAnalyze : undefined} />
        <Button
          title={selectedFile ? "Changer de fichier" : "Choisir un fichier"}
          icon="folder"
          variant={selectedFile ? "secondary" : "primary"}
          onPress={handlePickFile}
          disabled={loading}
        />
        {selectedFile && needsServer ? (
          <Button title="Basculer vers Serveur (API)" onPress={() => onChangeMode("server")} />
        ) : selectedFile ? (
          <Button title={loading ? "Analyse en cours" : "Analyser le fichier"} icon="search" onPress={handleAnalyze} loading={loading} />
        ) : null}
      </Card>
      {loading && (
        <LoadingCard
          title="Analyse du fichier"
          body={isLocalImage ? "Calcul ONNX local en cours sur l’appareil." : "L’envoi puis le calcul peuvent prendre plusieurs secondes."}
        />
      )}
    </>
  );
}

const styles = StyleSheet.create({
  allMediaLink: { flexDirection: "row", alignItems: "center", gap: space.xs, paddingVertical: space.xs },
  allMediaText: { color: colors.accent, fontSize: 14, fontWeight: "600" },
  file: {
    gap: space.sm,
    padding: space.lg,
    borderRadius: 15,
    borderWidth: 1,
    borderStyle: "dashed",
    borderColor: colors.line,
    backgroundColor: "#FBFCFD",
  },
  dropZone: {
    minHeight: 196,
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: space.xxl,
    gap: space.sm,
  },
  dropIcon: {
    width: 52,
    height: 52,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: colors.accentSoft,
    borderRadius: 15,
    marginBottom: space.xs,
  },
  selectedFile: {
    flexDirection: "row",
    alignItems: "center",
    gap: space.md,
    padding: space.md,
    borderRadius: 15,
    backgroundColor: colors.sunken,
    borderWidth: 1,
    borderColor: colors.line,
  },
  mediaFileIcon: {
    width: 62,
    height: 62,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: colors.accentSoft,
    borderRadius: 12,
  },
  previewImage: { width: 62, height: 62, borderRadius: 12, backgroundColor: colors.sunken },
  fileDetails: {
    flex: 1,
    gap: space.sm,
  },
});
