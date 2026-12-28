import React from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { HistoryRow } from "../components/HistoryRow";
import { Icon } from "../components/Icon";
import { Card } from "../components/ui";
import { computeStats } from "../storage";
import { colors, gradients, radius, space, type } from "../theme";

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

export function HomeScreen({ history, connection, status, onNavigate, onOpen }) {
  const connectionLabel = {
    checking: "Connexion au serveur",
    online: "Serveur connecté",
    offline: "Serveur injoignable, vérifier l’adresse",
  }[connection];
  const missing = [
    ["text_ready", "texte"],
    ["image_ready", "image"],
    ["audio_ready", "audio"],
    ["video_ready", "vidéo"],
  ].filter(([key]) => connection === "online" && !status?.[key]);

  return (
    <>
      <View style={styles.hero}>
        <Pressable
          accessibilityRole="button"
          onPress={() => onNavigate("settings")}
          hitSlop={10}
          style={styles.legend}
        >
          <View
            style={[
              styles.dot,
              { backgroundColor: { online: "#7FD6A8", offline: "#F19C84", checking: "#E4C56C" }[connection] },
            ]}
          />
          <Text style={styles.heroSmall}>{connectionLabel}</Text>
        </Pressable>
        <Text style={[type.display, { color: colors.onDark }]}>Ce texte vient-il d’une IA ?</Text>
        <Text style={[type.body, { color: colors.onDarkSoft }]}>
          Obtenez un verdict et les mots qui l’ont fait pencher.
        </Text>
        <Pressable
          accessibilityRole="button"
          onPress={() => onNavigate("text")}
          style={({ pressed }) => [styles.heroButton, pressed && { opacity: 0.85 }]}
        >
          <Text style={styles.heroButtonText}>Analyser un texte</Text>
          <Icon name="forward" color={colors.accent} size={16} />
        </Pressable>
      </View>

      {missing.length > 0 && (
        <Text style={type.small}>Modèle absent du serveur : {missing.map(([, label]) => label).join(", ")}.</Text>
      )}

      <Pressable
        accessibilityRole="button"
        onPress={() => onNavigate("media")}
        style={({ pressed }) => pressed && { opacity: 0.8 }}
      >
        <Card style={styles.mediaCard}>
          <Icon name="media" color={colors.accent} size={28} />
          <View style={{ flex: 1 }}>
            <Text style={type.heading}>Image, audio ou vidéo</Text>
            <Text style={type.small}>Importer un fichier à vérifier</Text>
          </View>
          <Icon name="forward" color={colors.inkMuted} size={16} />
        </Card>
      </Pressable>

      {history.length > 0 ? (
        <>
          <Statistics history={history} />
          <Card>
            <View style={styles.rowBetween}>
              <Text style={type.title}>Récemment</Text>
              <Pressable accessibilityRole="button" hitSlop={12} onPress={() => onNavigate("history")}>
                <Text style={styles.link}>Tout voir</Text>
              </Pressable>
            </View>
            {history.slice(0, 3).map((entry, index) => (
              <HistoryRow key={entry.id} first={index === 0} entry={entry} onPress={() => onOpen(entry)} />
            ))}
          </Card>
        </>
      ) : (
        <Card>
          <Text style={type.title}>Vos analyses</Text>
          <Text style={type.body}>Vos résultats et leurs statistiques apparaîtront ici après une première analyse.</Text>
        </Card>
      )}
    </>
  );
}

const styles = StyleSheet.create({
  hero: {
    backgroundColor: "#11423B",
    backgroundImage: gradients.hero,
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
