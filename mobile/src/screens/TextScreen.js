import React, { useState } from "react";
import { Keyboard, StyleSheet, Text, TextInput, View } from "react-native";

import { analyzeText } from "../api";
import { analyzeTextLocally, getEdgeTextLimits } from "../edge";
import { ResultView } from "../components/ResultView";
import { Button, Card, ErrorBanner, LoadingCard, ModuleIntro, Segmented } from "../components/ui";
import { colors, space, type } from "../theme";

// Used until the server has sent its own limits; the server always has the last word.
const FALLBACK_LIMITS = { min_words: 50, max_chars: 20000 };

export function TextScreen({ apiUrl, limits, onResult, scrollToTop }) {
  const [text, setText] = useState("");
  // Text runs 100% locally in pure JS (works even in Expo Go and offline).
  const [mode, setMode] = useState("local");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const edgeLimits = getEdgeTextLimits();
  const activeLimits = mode === "local" ? edgeLimits : { ...FALLBACK_LIMITS, ...limits };
  const { min_words: minWords, max_chars: maxChars } = activeLimits;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const tooLong = text.length > maxChars;
  const ready = words >= minWords && !tooLong;

  let hint = `${words} mots, prêt à analyser`;
  if (!words) hint = `Au moins ${minWords} mots sont nécessaires.`;
  else if (tooLong) hint = `Texte trop long : ${text.length} caractères sur ${maxChars} autorisés.`;
  else if (words < minWords) hint = `${words} mots sur ${minWords} minimum`;

  async function handleAnalyze() {
    if (!ready || loading) return;
    Keyboard.dismiss();
    setError("");
    setLoading(true);
    try {
      const data = mode === "local" ? analyzeTextLocally(text) : await analyzeText(apiUrl, text);
      setResult(data);
      onResult(text.trim().replace(/\s+/g, " ").slice(0, 90), data);
      scrollToTop();
    } catch (err) {
      setError(err.message || "L'analyse a échoué.");
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setText("");
    setResult(null);
    setError("");
    scrollToTop();
  }

  if (result) {
    return (
      <>
        <ResultView result={result} />
        <Button title="Modifier le texte" variant="secondary" onPress={() => setResult(null)} />
        <Button title="Analyser un autre texte" icon="search" onPress={handleReset} />
      </>
    );
  }

  return (
    <>
      <ModuleIntro
        label="01 / ANALYSE TEXTUELLE"
        title="Qui a écrit ce texte ?"
        body="Collez un texte en français ou en anglais. Vous verrez quels mots ont pesé."
        icon="text"
      />
      <Card>
        <Segmented
          value={mode}
          onChange={setMode}
          options={[
            { value: "local", label: "Local (Edge · hors-ligne)" },
            { value: "server", label: "Serveur (API)" },
          ]}
        />
        <View style={styles.editorHeader}>
          <Text style={type.heading}>Votre texte</Text>
          <View style={styles.wordCount}>
            <Text style={styles.wordCountText}>{words} mots</Text>
          </View>
        </View>
        <TextInput
          nativeID="analysis-text"
          accessibilityLabel="Texte à analyser"
          style={styles.input}
          value={text}
          onChangeText={setText}
          editable={!loading}
          multiline
          textAlignVertical="top"
          placeholder="Collez ou saisissez votre texte ici"
          placeholderTextColor={colors.inkMuted}
        />
        <View style={styles.track}>
          <View
            style={[
              styles.fill,
              { width: `${Math.min(1, words / minWords) * 100}%` },
              tooLong && { backgroundColor: colors.ai },
            ]}
          />
        </View>
        <Text style={[type.small, tooLong && { color: colors.ai }]}>{hint}</Text>
        <ErrorBanner message={error} onRetry={ready ? handleAnalyze : undefined} />
        <Button
          title={loading ? "Analyse en cours" : "Analyser le texte"}
          icon="search"
          onPress={handleAnalyze}
          disabled={!ready}
          loading={loading}
        />
        {!!text && !loading && <Button title="Effacer" variant="secondary" onPress={handleReset} />}
      </Card>
      {loading && <LoadingCard title="Lecture du texte" body="Le modèle calcule le score et le poids de chaque mot." />}
    </>
  );
}

const styles = StyleSheet.create({
  editorHeader: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  wordCount: { backgroundColor: colors.accentSoft, paddingHorizontal: 10, paddingVertical: 5, borderRadius: 10 },
  wordCountText: { color: colors.accent, fontSize: 14, lineHeight: 20, fontWeight: "600" },
  input: {
    minHeight: 230,
    maxHeight: 360,
    backgroundColor: colors.surface,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: colors.line,
    padding: space.lg,
    fontSize: 16,
    lineHeight: 24,
    color: colors.ink,
  },
  track: { height: 6, borderRadius: 3, backgroundColor: colors.sunken, overflow: "hidden" },
  fill: { height: 6, backgroundColor: colors.accent },
});
