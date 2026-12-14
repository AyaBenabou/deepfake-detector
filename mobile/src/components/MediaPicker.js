import React from "react";
import { ActivityIndicator, Image, Pressable, StyleSheet, Text, View } from "react-native";

const VIDEO_EXT = ["mp4", "mov", "avi", "mkv", "webm", "3gp"];
const AUDIO_EXT = ["mp3", "wav", "m4a", "opus", "ogg", "amr", "aac", "flac"];

function formatSize(bytes) {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

function getFileKind(file) {
  if (!file) return null;
  const mime = (file.mimeType || "").toLowerCase();
  if (mime.startsWith("image/")) return "image";
  if (mime.startsWith("video/")) return "video";
  if (mime.startsWith("audio/")) return "audio";
  const ext = (file.name || "").split(".").pop()?.toLowerCase();
  if (VIDEO_EXT.includes(ext)) return "video";
  if (AUDIO_EXT.includes(ext)) return "audio";
  return "image";
}

export default function MediaPicker({ file, mode, loading, onPick, onAnalyze, onSwitchToServer }) {
  const kind = getFileKind(file);
  const needsServer = mode === "local" && (kind === "video" || kind === "audio");

  return (
    <View style={styles.box}>
      <Pressable style={styles.pickBtn} onPress={onPick} disabled={loading}>
        <Text style={styles.pickText}>
          {file ? "Changer de fichier" : "Choisir un média (image / vidéo / audio)"}
        </Text>
      </Pressable>

      {file && (
        <View style={styles.preview}>
          {kind === "image" ? (
            <Image source={{ uri: file.uri }} style={styles.thumb} resizeMode="cover" />
          ) : (
            <View style={[styles.kindBadge, kind === "video" ? styles.videoBadge : styles.audioBadge]}>
              <Text style={styles.kindBadgeText}>{kind === "video" ? "VID" : "AUD"}</Text>
            </View>
          )}
          <View style={styles.meta}>
            <Text style={styles.name} numberOfLines={1}>{file.name}</Text>
            <Text style={styles.info}>
              {[file.mimeType || kind || "fichier", formatSize(file.size)].filter(Boolean).join(" · ")}
            </Text>
          </View>
        </View>
      )}

      {needsServer && (
        <View style={styles.hintBox}>
          <Text style={styles.hintText}>
            Les modèles {kind === "video" ? "vidéo (EfficientNet-B0 + ResNet50)" : "audio (ResNet-18 Log-Mel)"} tournent sur le serveur API.
          </Text>
          {onSwitchToServer && (
            <Pressable style={styles.hintBtn} onPress={onSwitchToServer}>
              <Text style={styles.hintBtnText}>Passer en mode Serveur (API)</Text>
            </Pressable>
          )}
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
  kindBadge: {
    width: 52,
    height: 52,
    borderRadius: 6,
    alignItems: "center",
    justifyContent: "center",
  },
  videoBadge: { backgroundColor: "#dbeafe" },
  audioBadge: { backgroundColor: "#ede9fe" },
  kindBadgeText: { fontWeight: "800", fontSize: 13, color: "#0f172a" },
  meta: { flex: 1 },
  name: { fontWeight: "600", color: "#0f172a" },
  info: { fontSize: 12, color: "#64748b", marginTop: 2 },
  hintBox: {
    padding: 10,
    borderRadius: 8,
    backgroundColor: "#eff6ff",
    borderWidth: 1,
    borderColor: "#bfdbfe",
    gap: 8,
  },
  hintText: { fontSize: 12, color: "#1e40af", lineHeight: 17 },
  hintBtn: {
    alignSelf: "flex-start",
    backgroundColor: "#1d4ed8",
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 6,
  },
  hintBtnText: { color: "#fff", fontWeight: "600", fontSize: 12 },
  runBtn: {
    backgroundColor: "#0f766e",
    borderRadius: 10,
    paddingVertical: 14,
    alignItems: "center",
  },
  disabled: { opacity: 0.45 },
  runText: { color: "#fff", fontWeight: "700", fontSize: 15 },
});
