import React from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { HistoryRow } from "../components/HistoryRow";
import { Icon } from "../components/Icon";
import { Card } from "../components/ui";
import { computeStats } from "../storage";
import { colors, radius, space, type } from "../theme";

const SPLIT = [
  { key: "ai", label: "IA", color: colors.ai },
  { key: "uncertain", label: "Incertain", color: "#D9A93A" },
  { key: "human", label: "Humain ou réel", color: colors.human },
];

function Statistics({ history }) {
  const stats = computeStats(history);
  return (
    <Card>
      <View style={styles.rowBetween}>
        <Text style={type.title}>Vos analyses</Text>
        <Text style={styles.total}>{stats.total}</Text>
      </View>
      <View style={styles.split}>
        {SPLIT.filter(({ key }) => stats[key] > 0).map(({ key, color }) => (
          <View key={key} style={[styles.splitPart, { flex: stats[key], backgroundColor: color }]} />
        ))}
      </View>
      {SPLIT.map(({ key, label, color }) => (
        <View key={key} style={styles.rowBetween}>
          <View style={styles.legend}>
            <View style={[styles.dot, { backgroundColor: color }]} />
            <Text style={type.body}>{label}</Text>
          </View>
          <Text style={type.figure}>{stats[key]}</Text>
        </View>
      ))}
      <Text style={type.small}>
        Textes : {stats.text} · Images : {stats.image} · Audios : {stats.audio} · Vidéos : {stats.video}
      </Text>
    </Card>
  );
}

export function HomeScreen({ history, connection, mode, onNavigate, onOpen }) {
  const connectionLabel = {
    checking: "Connexion au serveur",
    online: "Serveur connecté",
    offline: mode === "local" ? "Serveur injoignable (mode local actif)" : "Serveur injoignable, vérifier l’adresse",
  }[connection];

  return (
    <>
      <View style={styles.hero}>
        <Text style={[type.display, { color: colors.onDark }]}>Vérifiez un contenu généré par IA</Text>
        <Text style={[type.body, { color: colors.onDarkSoft }]}>
          Texte, image, audio ou vidéo : chaque verdict indique ce qui a pesé dans la décision.
        </Text>
        <Pressable
          accessibilityRole="button"
          onPress={() => onNavigate("text")}
          style={({ pressed }) => [styles.heroButton, pressed && { opacity: 0.85 }]}
        >
          <Icon name="text" color={colors.accent} size={18} />
          <Text style={styles.heroButtonText}>Analyser un texte</Text>
        </Pressable>
        <Text style={styles.heroSmall}>
          Mode image : {mode === "local" ? "Local (ONNX)" : "Serveur (API)"} · {connectionLabel}
        </Text>
      </View>

      <Pressable accessibilityRole="button" onPress={() => onNavigate("media")}>
        <Card style={styles.mediaCard}>
          <View style={{ flex: 1, gap: space.xs }}>
            <Text style={type.title}>Image, audio ou vidéo</Text>
            <Text style={type.body}>
              {mode === "local"
                ? "Images analysées en local sur l’appareil ; audio et vidéo via l’API serveur."
                : "Chaque fichier est routé vers le modèle serveur adapté."}
            </Text>
          </View>
          <Icon name="forward" color={colors.accent} size={20} />
        </Card>
      </Pressable>

      {history.length > 0 && (
        <>
          <Statistics history={history} />
          <Card>
            <View style={styles.rowBetween}>
              <Text style={type.title}>Dernières analyses</Text>
              <Pressable accessibilityRole="button" hitSlop={8} onPress={() => onNavigate("history")}>
                <Text style={styles.link}>Tout voir</Text>
              </Pressable>
            </View>
            {history.slice(0, 3).map((entry, index) => (
              <HistoryRow key={entry.id} first={index === 0} entry={entry} onPress={() => onOpen(entry)} />
            ))}
          </Card>
        </>
      )}
    </>
  );
}

const styles = StyleSheet.create({
  hero: {
    backgroundColor: colors.accent,
    borderRadius: radius.lg,
    padding: space.xxl - 4,
    gap: space.md,
  },
  heroSmall: { fontSize: 13, color: colors.onDarkSoft },
  heroButton: {
    marginTop: space.sm,
    minHeight: 50,
    borderRadius: radius.md,
    backgroundColor: colors.onDark,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: space.sm,
  },
  heroButtonText: { fontSize: 15, fontWeight: "700", color: colors.accent },
  mediaCard: { flexDirection: "row", alignItems: "center", gap: space.lg },
  rowBetween: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  total: { fontSize: 26, fontWeight: "700", color: colors.ink },
  split: { flexDirection: "row", gap: 2, height: 10 },
  splitPart: { height: 10, borderRadius: 3 },
  legend: { flexDirection: "row", alignItems: "center", gap: space.sm },
  dot: { width: 9, height: 9, borderRadius: 5 },
  link: { fontSize: 14, fontWeight: "700", color: colors.accent },
});
