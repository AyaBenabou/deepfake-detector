import React from "react";
import { Image, StyleSheet, Text, View } from "react-native";

const COLORS = {
  reel: { bg: "#dcfce7", text: "#166534", bar: "#16a34a" },
  incertain: { bg: "#fef3c7", text: "#92400e", bar: "#d97706" },
  genere: { bg: "#fee2e2", text: "#991b1b", bar: "#dc2626" },
};

const FIABILITE_LABELS = {
  faible: "Faible",
  moyenne: "Moyenne",
  elevee: "Élevée",
};

export default function ResultCard({ result }) {
  const theme = COLORS[result.verdict] || COLORS.incertain;
  const pct = Math.round(result.score * 100);
  const heatmapUri = result.heatmap
    ? result.heatmap.startsWith("data:")
      ? result.heatmap
      : `data:image/png;base64,${result.heatmap}`
    : null;

  const modelEntries = result.models ? Object.entries(result.models) : [];
  const extraMeta = [
    result.duration_seconds != null ? `Durée : ${result.duration_seconds}s` : null,
    result.sampled_frames != null ? `${result.sampled_frames} images` : null,
    result.elapsed_seconds != null ? `${result.elapsed_seconds}s d'analyse` : null,
  ].filter(Boolean);

  return (
    <View style={styles.card}>
      <View style={styles.header}>
        <View style={[styles.badge, { backgroundColor: theme.bg }]}>
          <Text style={[styles.badgeText, { color: theme.text }]}>{result.label}</Text>
        </View>
        <Text style={styles.score}>{pct} %</Text>
      </View>

      <View style={styles.barBg}>
        <View style={[styles.barFill, { width: `${pct}%`, backgroundColor: theme.bar }]} />
      </View>

      <Text style={styles.meta}>
        Modalité : {result.modalite} · Fiabilité : {FIABILITE_LABELS[result.fiabilite] || result.fiabilite}
        {result.execution ? ` · Mode : ${result.execution}` : ""}
      </Text>

      {extraMeta.length > 0 && (
        <Text style={styles.subMeta}>{extraMeta.join(" · ")}</Text>
      )}

      {result.stub && (
        <Text style={styles.stub}>
          Mode local : utilisez l&apos;onglet Serveur (API) pour analyser la vidéo et l&apos;audio.
        </Text>
      )}

      {result.explication && (
        <Text style={styles.explanation}>{result.explication}</Text>
      )}

      {modelEntries.length > 0 && (
        <View style={styles.visualBox}>
          <Text style={styles.visualTitle}>Détail par modèle</Text>
          {modelEntries.map(([name, val]) => (
            <View key={name} style={styles.modelRow}>
              <Text style={styles.modelName}>{name}</Text>
              <Text style={styles.modelScore}>{Math.round(val * 100)} %</Text>
            </View>
          ))}
        </View>
      )}

      {heatmapUri && (
        <View style={styles.visualBox}>
          <Text style={styles.visualTitle}>Image d&apos;analyse (zones influentes)</Text>
          <Image
            style={styles.heatmap}
            resizeMode="contain"
            source={{ uri: heatmapUri }}
          />
        </View>
      )}

      {result.segments?.length > 0 && (
        <View style={styles.visualBox}>
          <Text style={styles.visualTitle}>Segments suspects</Text>
          {result.segments.map((seg, idx) => {
            const start = seg.debut ?? seg.t_debut ?? 0;
            const end = seg.fin ?? seg.t_fin ?? 0;
            return (
              <Text key={idx} style={styles.segment}>
                {Number(start).toFixed(1)}s – {Number(end).toFixed(1)}s : {Math.round(seg.score * 100)} %
              </Text>
            );
          })}
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    marginTop: 20,
    padding: 16,
    borderRadius: 12,
    backgroundColor: "#f8fafc",
    borderWidth: 1,
    borderColor: "#e2e8f0",
    gap: 10,
  },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  badge: { paddingHorizontal: 10, paddingVertical: 5, borderRadius: 8 },
  badgeText: { fontWeight: "700", fontSize: 14 },
  score: { fontSize: 22, fontWeight: "800", color: "#0f172a" },
  barBg: {
    height: 8,
    borderRadius: 4,
    backgroundColor: "#e2e8f0",
    overflow: "hidden",
  },
  barFill: { height: "100%", borderRadius: 4 },
  meta: { fontSize: 13, color: "#475569" },
  subMeta: { fontSize: 12, color: "#64748b", marginTop: -4 },
  stub: {
    fontSize: 12,
    color: "#92400e",
    backgroundColor: "#fef3c7",
    padding: 8,
    borderRadius: 6,
  },
  explanation: { fontSize: 14, lineHeight: 20, color: "#1e293b" },
  visualBox: { marginTop: 4, gap: 6 },
  visualTitle: { fontSize: 13, fontWeight: "600", color: "#334155" },
  modelRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    paddingVertical: 4,
    paddingHorizontal: 8,
    borderRadius: 6,
    backgroundColor: "#fff",
    borderWidth: 1,
    borderColor: "#e2e8f0",
  },
  modelName: { fontSize: 13, color: "#334155" },
  modelScore: { fontSize: 13, fontWeight: "700", color: "#0f172a" },
  heatmap: {
    width: "100%",
    height: 260,
    borderRadius: 8,
    backgroundColor: "#0f172a",
  },
  segment: { fontSize: 13, color: "#334155" },
});
