import React, { useState } from "react";
import {
  ActivityIndicator,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from "react-native";
import { StatusBar } from "expo-status-bar";
import * as DocumentPicker from "expo-document-picker";

import {
  DEFAULT_API_URL,
  analyzeMedia,
  detectMediaType,
  fetchServerStatus,
} from "./src/api";

function formatFileSize(bytes) {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

function getVerdictTheme(label) {
  if (label === "probablement généré") {
    return { bg: "#FEE2E2", border: "#EF4444", text: "#991B1B", bar: "#DC2626", title: "Contenu suspect (IA)" };
  }
  if (label === "probablement réel") {
    return { bg: "#DCFCE7", border: "#22C55E", text: "#166534", bar: "#16A34A", title: "Contenu probablement réel" };
  }
  return { bg: "#FEF3C7", border: "#F59E0B", text: "#92400E", bar: "#D97706", title: "Résultat incertain" };
}

export default function App() {
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URL);
  const [showSettings, setShowSettings] = useState(false);
  const [serverStatus, setServerStatus] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  async function handleCheckServer() {
    setError("");
    try {
      const status = await fetchServerStatus(apiUrl);
      setServerStatus(status);
    } catch (err) {
      setServerStatus(null);
      setError(`Impossible de joindre l'API : ${err.message}`);
    }
  }

  async function handlePickFile() {
    setError("");
    try {
      const picked = await DocumentPicker.getDocumentAsync({
        type: ["audio/*", "video/*"],
        copyToCacheDirectory: true,
        multiple: false,
      });
      if (picked.canceled || !picked.assets?.length) return;

      const asset = picked.assets[0];
      const mediaType = detectMediaType(asset.name, asset.mimeType);
      if (mediaType === "unknown") {
        setError("Format non supporté. Choisissez un fichier audio (WAV, MP3, OGG, M4A) ou vidéo (MP4, MOV, AVI).");
        return;
      }

      setSelectedFile({ ...asset, mediaType });
      setResult(null);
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
  }

  const verdict = result ? getVerdictTheme(result.label) : null;
  const fakePercent = result ? Math.round(result.score * 1000) / 10 : 0;

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.container}>
        {/* Header */}
        <View style={styles.header}>
          <View>
            <Text style={styles.title}>DeepFake Detector</Text>
            <Text style={styles.subtitle}>Analyse audio & vidéo par IA</Text>
          </View>
          <TouchableOpacity
            style={styles.settingsButton}
            onPress={() => setShowSettings((prev) => !prev)}
          >
            <Text style={styles.settingsButtonText}>{showSettings ? "Fermer" : "API"}</Text>
          </TouchableOpacity>
        </View>

        {/* Server URL configuration (collapsible for LAN testing) */}
        {showSettings && (
          <View style={styles.card}>
            <Text style={styles.sectionTitle}>Adresse du serveur FastAPI</Text>
            <Text style={styles.hint}>
              Sur téléphone physique, utilisez l’IP locale de votre PC (ex. http://192.168.1.25:8000).
            </Text>
            <TextInput
              style={styles.input}
              value={apiUrl}
              onChangeText={setApiUrl}
              autoCapitalize="none"
              autoCorrect={false}
              keyboardType="url"
              placeholder="http://192.168.1.10:8000"
            />
            <TouchableOpacity style={styles.secondaryButton} onPress={handleCheckServer}>
              <Text style={styles.secondaryButtonText}>Tester la connexion</Text>
            </TouchableOpacity>
            {serverStatus && (
              <Text style={styles.statusOk}>
                Connecté — Audio: {serverStatus.audio_ready ? "OK" : "absent"} · Vidéo:{" "}
                {serverStatus.video_ready ? "OK" : "absent"}
              </Text>
            )}
          </View>
        )}

        {/* File Picker Card */}
        <View style={styles.card}>
          <Text style={styles.sectionTitle}>1. Importer un fichier</Text>
          <Text style={styles.hint}>
            Audio (WAV, MP3, OGG, OPUS, M4A) ou Vidéo (MP4, MOV, AVI) — le modèle est sélectionné automatiquement.
          </Text>

          <TouchableOpacity
            style={styles.secondaryButton}
            onPress={handlePickFile}
            disabled={loading}
          >
            <Text style={styles.secondaryButtonText}>
              {selectedFile ? "Changer de fichier" : "Choisir un audio ou une vidéo"}
            </Text>
          </TouchableOpacity>

          {selectedFile && (
            <View style={styles.fileBox}>
              <View style={styles.fileRow}>
                <View style={styles.badge}>
                  <Text style={styles.badgeText}>{selectedFile.mediaType.toUpperCase()}</Text>
                </View>
                <Text style={styles.fileName} numberOfLines={1}>
                  {selectedFile.name}
                </Text>
              </View>
              {!!selectedFile.size && (
                <Text style={styles.fileMeta}>{formatFileSize(selectedFile.size)}</Text>
              )}
            </View>
          )}

          {!!error && <Text style={styles.errorText}>{error}</Text>}

          <TouchableOpacity
            style={[
              styles.primaryButton,
              (!selectedFile || loading) && styles.primaryButtonDisabled,
            ]}
            onPress={handleAnalyze}
            disabled={!selectedFile || loading}
          >
            {loading ? (
              <ActivityIndicator color="#FFFFFF" />
            ) : (
              <Text style={styles.primaryButtonText}>Analyser</Text>
            )}
          </TouchableOpacity>
        </View>

        {/* Result Card */}
        {result && verdict && (
          <View style={styles.card}>
            <Text style={styles.sectionTitle}>2. Résultat de l’analyse</Text>

            <View
              style={[
                styles.verdictBanner,
                { backgroundColor: verdict.bg, borderColor: verdict.border },
              ]}
            >
              <Text style={[styles.verdictTitle, { color: verdict.text }]}>
                {verdict.title}
              </Text>
              <Text style={[styles.verdictScore, { color: verdict.text }]}>
                Probabilité IA : {fakePercent}%
              </Text>
              <View style={styles.progressTrack}>
                <View
                  style={[
                    styles.progressFill,
                    { width: `${Math.min(100, Math.max(0, fakePercent))}%`, backgroundColor: verdict.bar },
                  ]}
                />
              </View>
            </View>

            <Text style={styles.label}>Explication</Text>
            <Text style={styles.explanation}>{result.explication}</Text>

            {Array.isArray(result.segments) && result.segments.length > 0 && (
              <View style={styles.segmentsBlock}>
                <Text style={styles.label}>Analyse par fenêtre temporelle (4s)</Text>
                {result.segments.map((seg, idx) => {
                  const pct = Math.round(seg.score * 100);
                  const isSuspect = seg.score >= 0.5;
                  return (
                    <View key={`${seg.t_debut}-${idx}`} style={styles.segmentRow}>
                      <Text style={styles.segmentTime}>
                        {seg.t_debut.toFixed(1)}s – {seg.t_fin.toFixed(1)}s
                      </Text>
                      <View style={styles.segmentBarTrack}>
                        <View
                          style={[
                            styles.segmentBarFill,
                            {
                              width: `${pct}%`,
                              backgroundColor: isSuspect ? "#DC2626" : "#16A34A",
                            },
                          ]}
                        />
                      </View>
                      <Text style={[styles.segmentScore, isSuspect && styles.segmentScoreSuspect]}>
                        {pct}%
                      </Text>
                    </View>
                  );
                })}
              </View>
            )}

            <View style={styles.metaBlock}>
              <Text style={styles.metaText}>
                Type : {result.media_type} · Durée : {result.duration_seconds}s · Temps :{" "}
                {result.elapsed_seconds}s
              </Text>
              {result.models && (
                <Text style={styles.metaText}>
                  Modèle(s) : {Object.keys(result.models).join(", ")}
                </Text>
              )}
            </View>

            <TouchableOpacity style={styles.secondaryButton} onPress={handleReset}>
              <Text style={styles.secondaryButtonText}>Nouvelle analyse</Text>
            </TouchableOpacity>
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: "#F1F5F9" },
  container: { padding: 20, gap: 16 },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginTop: 8,
  },
  title: { fontSize: 24, fontWeight: "700", color: "#0F172A" },
  subtitle: { fontSize: 14, color: "#475569", marginTop: 2 },
  settingsButton: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 10,
    backgroundColor: "#E2E8F0",
  },
  settingsButtonText: { fontSize: 13, fontWeight: "600", color: "#1E293B" },
  card: {
    backgroundColor: "#FFFFFF",
    borderRadius: 16,
    padding: 16,
    gap: 12,
    shadowColor: "#0F172A",
    shadowOpacity: 0.06,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 2 },
    elevation: 2,
  },
  sectionTitle: { fontSize: 16, fontWeight: "700", color: "#0F172A" },
  hint: { fontSize: 13, color: "#64748B", lineHeight: 18 },
  input: {
    borderWidth: 1,
    borderColor: "#CBD5E1",
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 14,
    color: "#0F172A",
  },
  statusOk: { fontSize: 13, color: "#15803D", fontWeight: "600" },
  primaryButton: {
    backgroundColor: "#0F172A",
    paddingVertical: 14,
    borderRadius: 12,
    alignItems: "center",
  },
  primaryButtonDisabled: { opacity: 0.45 },
  primaryButtonText: { color: "#FFFFFF", fontSize: 15, fontWeight: "700" },
  secondaryButton: {
    backgroundColor: "#EFF6FF",
    borderWidth: 1,
    borderColor: "#BFDBFE",
    paddingVertical: 12,
    borderRadius: 12,
    alignItems: "center",
  },
  secondaryButtonText: { color: "#1D4ED8", fontSize: 14, fontWeight: "600" },
  fileBox: {
    backgroundColor: "#F8FAFC",
    borderWidth: 1,
    borderColor: "#E2E8F0",
    borderRadius: 10,
    padding: 12,
    gap: 4,
  },
  fileRow: { flexDirection: "row", alignItems: "center", gap: 8 },
  badge: {
    backgroundColor: "#0F172A",
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 6,
  },
  badgeText: { color: "#FFFFFF", fontSize: 11, fontWeight: "700" },
  fileName: { flex: 1, fontSize: 14, fontWeight: "600", color: "#0F172A" },
  fileMeta: { fontSize: 12, color: "#64748B" },
  errorText: { fontSize: 13, color: "#DC2626", fontWeight: "500" },
  verdictBanner: {
    borderWidth: 1,
    borderRadius: 12,
    padding: 14,
    gap: 8,
  },
  verdictTitle: { fontSize: 17, fontWeight: "700" },
  verdictScore: { fontSize: 14, fontWeight: "600" },
  progressTrack: {
    height: 8,
    borderRadius: 4,
    backgroundColor: "rgba(15, 23, 42, 0.12)",
    overflow: "hidden",
  },
  progressFill: { height: "100%", borderRadius: 4 },
  label: { fontSize: 13, fontWeight: "700", color: "#334155", marginTop: 4 },
  explanation: { fontSize: 14, color: "#1E293B", lineHeight: 20 },
  segmentsBlock: { gap: 8, marginTop: 4 },
  segmentRow: { flexDirection: "row", alignItems: "center", gap: 8 },
  segmentTime: { width: 88, fontSize: 12, color: "#475569" },
  segmentBarTrack: {
    flex: 1,
    height: 8,
    borderRadius: 4,
    backgroundColor: "#E2E8F0",
    overflow: "hidden",
  },
  segmentBarFill: { height: "100%", borderRadius: 4 },
  segmentScore: { width: 38, textAlign: "right", fontSize: 12, fontWeight: "600", color: "#166534" },
  segmentScoreSuspect: { color: "#DC2626" },
  metaBlock: {
    borderTopWidth: 1,
    borderTopColor: "#E2E8F0",
    paddingTop: 10,
    gap: 2,
  },
  metaText: { fontSize: 12, color: "#64748B" },
});
