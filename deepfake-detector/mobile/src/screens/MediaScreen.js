import React, { useState } from "react";
import { StyleSheet, Text, View } from "react-native";
import * as DocumentPicker from "expo-document-picker";

import { analyzeMedia, detectMediaType } from "../api";
import { ResultView } from "../components/ResultView";
import { Badge, Button, Card, ErrorBanner, LoadingCard } from "../components/ui";
import { colors, radius, space, type } from "../theme";

const TYPE_LABELS = { image: "Image", audio: "Audio", video: "Vidéo" };

function formatFileSize(bytes) {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

export function MediaScreen({ apiUrl, status, onResult, scrollToTop }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  // Only claim a model is missing when the server said so.
  const unavailable = !!selectedFile && status?.[`${selectedFile.mediaType}_ready`] === false;

  async function handlePickFile() {
    setError("");
    try {
      const picked = await DocumentPicker.getDocumentAsync({
        type: ["image/*", "audio/*", "video/*"],
        copyToCacheDirectory: true,
        multiple: false,
      });
      if (picked.canceled || !picked.assets?.length) return;

      const asset = picked.assets[0];
      const mediaType = detectMediaType(asset.name, asset.mimeType);
      if (mediaType === "unknown") {
        setError("Format non supporté. Choisissez une image (JPG, PNG, WEBP), un audio (WAV, MP3, OGG, M4A) ou une vidéo (MP4, MOV, AVI).");
        return;
      }
      setSelectedFile({ ...asset, mediaType });
    } catch (err) {
      setError(`Erreur lors de la sélection du fichier : ${err.message}`);
    }
  }

  async function handleAnalyze() {
    if (!selectedFile || loading) return;
    setError("");
    setLoading(true);
    try {
      const data = await analyzeMedia(apiUrl, selectedFile);
      setResult(data);
      onResult(selectedFile.name || "Média", data);
      scrollToTop();
    } catch (err) {
      setError(err.message || "L'analyse a échoué.");
    } finally {
      setLoading(false);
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
        <Button title="Analyser un autre fichier" onPress={handleReset} />
      </>
    );
  }

  return (
    <>
      <View style={{ gap: space.xs }}>
        <Text style={type.display}>Image, audio et vidéo</Text>
        <Text style={type.body}>Le modèle adapté est choisi selon le fichier importé.</Text>
      </View>
      <Card>
        {selectedFile ? (
          <View style={styles.file}>
            <Badge label={TYPE_LABELS[selectedFile.mediaType]} />
            <Text style={type.heading} numberOfLines={2}>
              {selectedFile.name}
            </Text>
            {!!selectedFile.size && <Text style={type.small}>{formatFileSize(selectedFile.size)}</Text>}
          </View>
        ) : (
          <View style={styles.file}>
            <Text style={type.heading}>Aucun fichier choisi</Text>
            <Text style={type.small}>Image : JPG, PNG, WEBP, BMP (20 Mo maximum)</Text>
            <Text style={type.small}>Audio : WAV, MP3, OGG, OPUS, FLAC, M4A, AAC (50 Mo maximum)</Text>
            <Text style={type.small}>Vidéo : MP4, MOV, AVI (500 Mo maximum)</Text>
          </View>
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
          variant={selectedFile ? "secondary" : "primary"}
          onPress={handlePickFile}
          disabled={loading}
        />
        {selectedFile && (
          <Button title={loading ? "Analyse en cours" : "Analyser le fichier"} onPress={handleAnalyze} loading={loading} />
        )}
      </Card>
      {loading && <LoadingCard title="Analyse du fichier" body="L’envoi puis le calcul peuvent prendre plusieurs secondes." />}
    </>
  );
}

const styles = StyleSheet.create({
  file: {
    gap: space.sm,
    padding: space.lg,
    borderRadius: radius.md,
    borderWidth: 1,
    borderStyle: "dashed",
    borderColor: "#B9C2BA",
    backgroundColor: colors.canvas,
  },
});
