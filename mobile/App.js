import React, { useEffect, useState } from "react";
import { SafeAreaView, ScrollView, StyleSheet, Text } from "react-native";
import { StatusBar } from "expo-status-bar";
import * as DocumentPicker from "expo-document-picker";

import { checkHealth } from "./src/api";
import { analyzeMedia } from "./src/analyze";
import { DEFAULT_API_URL, DEFAULT_MODE } from "./src/config";
import ModeBar from "./src/components/ModeBar";
import MediaPicker from "./src/components/MediaPicker";
import ResultCard from "./src/components/ResultCard";

export default function App() {
  const [mode, setMode] = useState(DEFAULT_MODE);
  const apiUrl = DEFAULT_API_URL;
  const [serverStatus, setServerStatus] = useState(null);
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const testServer = async () => {
    setServerStatus({ ok: true, message: "Vérification..." });
    try {
      const data = await checkHealth(apiUrl);
      const active = Object.entries(data.models || {})
        .filter(([, ready]) => ready)
        .map(([name]) => name);
      const inactive = Object.entries(data.models || {})
        .filter(([, ready]) => !ready)
        .map(([name]) => name);
      const suffix = inactive.length ? ` · poids manquants : ${inactive.join(", ")}` : "";
      setServerStatus({
        ok: true,
        message: `Connecté · actifs : ${active.join(", ") || "aucun"}${suffix}`,
      });
    } catch (e) {
      setServerStatus({ ok: false, message: `Injoignable : ${e.message}` });
    }
  };

  useEffect(() => {
    if (mode === "server") {
      testServer();
    }
  }, [mode]);

  const pickFile = async () => {
    const res = await DocumentPicker.getDocumentAsync({
      type: ["image/*", "video/*", "audio/*"],
      copyToCacheDirectory: true,
    });
    if (!res.canceled && res.assets?.length) {
      setFile(res.assets[0]);
      setResult(null);
      setError(null);
    }
  };

  const runAnalysis = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await analyzeMedia({ mode, apiUrl, file }));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.title}>SynthScan</Text>
        <Text style={styles.subtitle}>
          Détection de contenus générés par IA (image, vidéo, audio)
        </Text>

        <ModeBar
          mode={mode}
          onChangeMode={(m) => { setMode(m); setError(null); }}
          apiUrl={apiUrl}
          status={serverStatus}
          onTest={testServer}
        />

        <MediaPicker
          file={file}
          mode={mode}
          loading={loading}
          onPick={pickFile}
          onAnalyze={runAnalysis}
          onSwitchToServer={() => { setMode("server"); setError(null); setResult(null); }}
        />

        {error && <Text style={styles.error}>{error}</Text>}
        {result && <ResultCard result={result} />}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#fff" },
  content: {
    padding: 20,
    paddingTop: 48,
    maxWidth: 560,
    width: "100%",
    alignSelf: "center",
  },
  title: { fontSize: 26, fontWeight: "800", color: "#0f172a" },
  subtitle: { fontSize: 13, color: "#64748b", marginTop: 2, marginBottom: 18 },
  error: {
    marginTop: 14,
    padding: 10,
    borderRadius: 8,
    backgroundColor: "#fee2e2",
    color: "#991b1b",
    fontSize: 13,
  },
});
