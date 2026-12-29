import React from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { colors, formatPercent, getVerdict, space, type } from "../theme";
import { Badge } from "./ui";

const TYPE_LABELS = { text: "Texte", image: "Image", audio: "Audio", video: "Vidéo" };

function formatDate(timestamp) {
  const d = new Date(timestamp);
  const two = (n) => String(n).padStart(2, "0");
  return `${two(d.getDate())}/${two(d.getMonth() + 1)}/${d.getFullYear()} à ${two(d.getHours())}:${two(d.getMinutes())}`;
}

export function HistoryRow({ entry, onPress, first }) {
  const verdict = getVerdict(entry.result);
  const mediaType = entry.result.media_type || entry.result.modalite;
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      style={({ pressed }) => [styles.row, first && styles.first, pressed && { opacity: 0.7 }]}
    >
      <View style={styles.main}>
        <Text style={styles.title} numberOfLines={2}>
          {entry.title}
        </Text>
        <Text style={type.small}>
          {TYPE_LABELS[mediaType] || mediaType} · {formatDate(entry.date)}
        </Text>
      </View>
      <View style={styles.side}>
        <Badge label={verdict.short} color={verdict.color} background={verdict.soft} style={styles.badge} />
        <Text style={type.small}>IA {formatPercent(entry.result.score)}</Text>
      </View>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  row: {
    flexDirection: "row",
    gap: space.md,
    paddingVertical: space.md,
    borderTopWidth: 1,
    borderTopColor: colors.line,
  },
  first: { borderTopWidth: 0, paddingTop: 0 },
  main: { flex: 1, gap: space.xs },
  title: { fontSize: 15, lineHeight: 20, fontWeight: "600", color: colors.ink },
  badge: { alignSelf: "flex-end" },
  side: { alignItems: "flex-end", gap: space.xs },
});
