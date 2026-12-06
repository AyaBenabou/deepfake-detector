import React from "react";
import { ActivityIndicator, Image, Pressable, StyleSheet, Text, View } from "react-native";

function formatSize(bytes) {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

export default function MediaPicker({ file, loading, onPick, onAnalyze }) {
  const isImage = file?.mimeType?.startsWith("image/");

  return (
    <View style={styles.box}>
      <Pressable style={styles.pickBtn} onPress={onPick} disabled={loading}>
        <Text style={styles.pickText}>
          {file ? "Changer de fichier" : "Choisir un média (image / vidéo / audio)"}
        </Text>
      </Pressable>

      {file && (
        <View style={styles.preview}>
          {isImage && (
            <Image source={{ uri: file.uri }} style={styles.thumb} resizeMode="cover" />
          )}
          <View style={styles.meta}>
            <Text style={styles.name} numberOfLines={1}>{file.name}</Text>
            <Text style={styles.info}>
              {[file.mimeType || "fichier", formatSize(file.size)].filter(Boolean).join(" · ")}
            </Text>
          </View>
        </View>
      )}

      <Pressable
        style={[styles.runBtn, (!file || loading) && styles.disabled]}
        onPress={onAnalyze}
        disabled={!file || loading}
      >
        {loading ? (
          <ActivityIndicator color="#fff" />
        ) : (
          <Text style={styles.runText}>Analyser</Text>
        )}
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  box: { gap: 12 },
  pickBtn: {
    borderWidth: 1.5,
    borderStyle: "dashed",
    borderColor: "#0f766e",
    borderRadius: 10,
    padding: 14,
    alignItems: "center",
    backgroundColor: "#f0fdfa",
  },
  pickText: { color: "#0f766e", fontWeight: "600" },
  preview: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    padding: 10,
    borderRadius: 8,
    backgroundColor: "#f8fafc",
    borderWidth: 1,
    borderColor: "#e2e8f0",
  },
  thumb: { width: 52, height: 52, borderRadius: 6, backgroundColor: "#e2e8f0" },
  meta: { flex: 1 },
  name: { fontWeight: "600", color: "#0f172a" },
  info: { fontSize: 12, color: "#64748b", marginTop: 2 },
  runBtn: {
    backgroundColor: "#0f766e",
    borderRadius: 10,
    paddingVertical: 14,
    alignItems: "center",
  },
  disabled: { opacity: 0.45 },
  runText: { color: "#fff", fontWeight: "700", fontSize: 15 },
});
