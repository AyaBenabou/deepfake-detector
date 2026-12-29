import React from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { HistoryRow } from "../components/HistoryRow";
import { Icon } from "../components/Icon";
import { Card } from "../components/ui";
import { computeStats } from "../storage";
import { colors, shadow, space, type } from "../theme";

const ANALYSIS_OPTIONS = [
  { key: "text", title: "Texte", description: "Repérer un contenu rédigé par IA", color: colors.accent, pale: colors.accentSoft },
  { key: "image", title: "Image", description: "Vérifier l’origine d’une image", color: colors.human, pale: colors.humanSoft },
  { key: "audio", title: "Audio", description: "Analyser une voix ou un son", color: colors.accent, pale: colors.accentSoft },
  { key: "video", title: "Vidéo", description: "Examiner une séquence vidéo", color: colors.uncertain, pale: colors.uncertainSoft },
];

const SPLIT = [
  { key: "ai", label: "IA", color: colors.ai },
  { key: "uncertain", label: "Incertain", color: colors.uncertain },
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

export function HomeScreen({ history, connection, status, mode, onNavigate, onOpen }) {
  const connectionLabel = {
    checking: "Connexion au serveur",
    online: "Serveur connecté",
    offline: mode === "local" ? "Hors-ligne · Local ONNX actif" : "Serveur injoignable, vérifier l’adresse",
  }[connection];
  const connectionColor = { online: colors.human, offline: mode === "local" ? colors.uncertain : colors.ai, checking: colors.uncertain }[connection];
  const missing = [
    ["text_ready", "texte"],
    ["image_ready", "image"],
    ["audio_ready", "audio"],
    ["video_ready", "vidéo"],
  ].filter(([key]) => connection === "online" && !status?.[key]);

  return (
    <>
      <View style={styles.hero}>
        <View pointerEvents="none" style={styles.heroSignal}>
          <View style={styles.heroSignalOuter} />
          <View style={styles.heroSignalMiddle} />
          <View style={styles.heroSignalInner} />
          <View style={styles.heroSignalCore} />
        </View>
        <View style={styles.heroTopRow}>
          <View style={styles.heroEyebrow}>
            <View style={styles.heroEyebrowMark} />
            <Text style={styles.heroEyebrowText}>SYSTÈME DE VÉRIFICATION</Text>
          </View>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel={connectionLabel}
            onPress={() => onNavigate("settings")}
            hitSlop={10}
            style={[styles.legend, styles.connectionStatus]}
          >
            <View style={[styles.dot, { backgroundColor: connectionColor }]} />
            <Text style={styles.heroSmall}>{connectionLabel}</Text>
          </Pressable>
        </View>
        <Text style={[type.display, styles.heroTitle]}>Quel contenu souhaitez-vous vérifier ?</Text>
        <Text style={[type.body, styles.heroDescription]}>
          Texte, image, audio ou vidéo : choisissez un format pour lancer l’analyse (image en {mode === "local" ? "local ONNX" : "mode serveur"}).
        </Text>
        <View style={styles.heroFooter}>
          <View style={styles.heroFooterRule} />
          <Text style={styles.heroFooterText}>QUATRE FORMATS · UNE SEULE INTERFACE</Text>
        </View>
      </View>

      {missing.length > 0 && (
        <Text style={type.small}>Modèle absent du serveur : {missing.map(([, label]) => label).join(", ")}.</Text>
      )}

      <View style={styles.menuSection}>
        <View style={styles.menuHeading}>
          <View style={styles.menuHeadingRow}>
            <Text style={type.title}>Choisir une analyse</Text>
            <View style={styles.formatCount}>
              <Text style={styles.formatCountNumber}>04</Text>
              <Text style={styles.formatCountLabel}>FORMATS</Text>
            </View>
          </View>
          <Text style={type.body}>Chaque format ouvre son espace d’analyse dédié.</Text>
        </View>
        <View style={styles.modeGrid}>
          {ANALYSIS_OPTIONS.map(({ key, title, description, color, pale }, index) => (
            <Pressable
              key={key}
              accessibilityRole="button"
              accessibilityLabel={`${title} : ${description}`}
              onPress={() => (key === "text" ? onNavigate("text") : onNavigate("media", key))}
              style={({ pressed }) => [
                styles.modeCard,
                { backgroundColor: pale, borderTopColor: color },
                pressed && styles.modeCardPressed,
              ]}
            >
              <View style={styles.modeCardTop}>
                <View style={styles.modeIcon}>
                  <Icon name={key} color={color} size={23} />
                </View>
                <Text style={[styles.modeIndex, { color }]}>0{index + 1}</Text>
              </View>
              <Text style={type.heading}>{title}</Text>
              <Text style={styles.modeDescription}>{description}</Text>
              <View style={styles.modeFooter}>
                <Text style={styles.modeAction}>ANALYSER</Text>
                <View style={styles.modeArrow}>
                  <Icon name="forward" color={color} size={16} />
                </View>
              </View>
            </Pressable>
          ))}
        </View>
      </View>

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
    position: "relative",
    overflow: "hidden",
    backgroundColor: colors.accent,
    borderRadius: 20,
    padding: space.xxl,
    gap: space.lg,
  },
  heroTopRow: { zIndex: 1, flexDirection: "row", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: space.sm },
  heroEyebrow: { flexDirection: "row", alignItems: "center", gap: space.sm },
  heroEyebrowMark: { width: 18, height: 2, borderRadius: 2, backgroundColor: colors.human },
  heroEyebrowText: { fontSize: 10, lineHeight: 14, fontWeight: "800", letterSpacing: 1, color: colors.onDarkSoft },
  heroSignal: { position: "absolute", width: 144, height: 144, top: 68, right: -24, alignItems: "center", justifyContent: "center", opacity: 0.17 },
  heroSignalOuter: { position: "absolute", width: 144, height: 144, borderRadius: 72, borderWidth: 1, borderColor: colors.onDarkSoft },
  heroSignalMiddle: { position: "absolute", width: 104, height: 104, borderRadius: 52, borderWidth: 1, borderColor: colors.onDarkSoft },
  heroSignalInner: { position: "absolute", width: 64, height: 64, borderRadius: 32, borderWidth: 1, borderColor: colors.onDarkSoft },
  heroSignalCore: { width: 9, height: 9, borderRadius: 5, backgroundColor: colors.human },
  heroSmall: { fontSize: 14, lineHeight: 19, color: colors.onDarkSoft },
  connectionStatus: {
    alignSelf: "flex-start",
    backgroundColor: "rgba(255,255,255,0.10)",
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  heroTitle: { zIndex: 1, fontSize: 29, lineHeight: 36, color: colors.onDark, maxWidth: 460 },
  heroDescription: { zIndex: 1, color: colors.onDarkSoft, maxWidth: 460 },
  heroFooter: { zIndex: 1, flexDirection: "row", alignItems: "center", gap: space.sm, marginTop: space.xs },
  heroFooterRule: { width: 24, height: 1, backgroundColor: "rgba(255,255,255,0.48)" },
  heroFooterText: { fontSize: 10, lineHeight: 14, fontWeight: "700", letterSpacing: 0.8, color: colors.onDarkSoft },
  menuSection: { gap: space.md },
  menuHeading: { gap: space.xs },
  menuHeadingRow: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: space.sm },
  formatCount: { flexDirection: "row", alignItems: "center", gap: 5, paddingHorizontal: 9, paddingVertical: 6, borderRadius: 9, backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.line },
  formatCountNumber: { fontSize: 13, fontWeight: "800", color: colors.accent, fontVariant: ["tabular-nums"] },
  formatCountLabel: { fontSize: 10, fontWeight: "700", letterSpacing: 0.55, color: colors.inkMuted },
  modeGrid: { flexDirection: "row", flexWrap: "wrap", gap: space.md },
  modeCard: {
    flexGrow: 1,
    flexBasis: "47%",
    aspectRatio: 1,
    minHeight: 180,
    padding: space.lg,
    justifyContent: "space-between",
    borderRadius: 17,
    borderWidth: 1,
    borderColor: colors.line,
    borderTopWidth: 3,
    ...shadow,
  },
  modeCardPressed: { opacity: 0.82, transform: [{ scale: 0.985 }] },
  modeCardTop: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  modeIcon: { width: 46, height: 46, alignItems: "center", justifyContent: "center", borderRadius: 14, backgroundColor: colors.surface },
  modeIndex: { fontSize: 13, fontWeight: "800", fontVariant: ["tabular-nums"], letterSpacing: 0.6 },
  modeDescription: { fontSize: 14, lineHeight: 20, color: colors.inkMuted },
  modeFooter: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: space.xs },
  modeAction: { fontSize: 10, lineHeight: 14, fontWeight: "700", letterSpacing: 0.55, color: colors.inkSoft },
  modeArrow: { width: 32, height: 32, borderRadius: 11, alignItems: "center", justifyContent: "center", backgroundColor: colors.surface },
  rowBetween: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: space.md },
  total: { fontSize: 24, fontWeight: "700", color: colors.ink },
  split: { flexDirection: "row", gap: 3, height: 7 },
  splitPart: { height: 7, borderRadius: 4 },
  legend: { flexDirection: "row", alignItems: "center", gap: space.sm },
  dot: { width: 9, height: 9, borderRadius: 5 },
  link: { fontSize: 14, fontWeight: "700", color: colors.accent },
});
