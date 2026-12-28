import React, { useState } from "react";
import { StyleSheet, Text, TextInput, View } from "react-native";

import { normalizeBaseUrl } from "../api";
import { Badge, Button, Card, ErrorBanner } from "../components/ui";
import { colors, radius, space, type } from "../theme";

const MODELS = [
  ["text_ready", "Texte"],
  ["image_ready", "Image"],
  ["audio_ready", "Audio"],
  ["video_ready", "Vidéo"],
];

export function SettingsScreen({ apiUrl, connection, status, error, onConnect }) {
  const [draft, setDraft] = useState(apiUrl);
  // A new address can be submitted while the previous one is still being tried.
  const checking = connection === "checking" && normalizeBaseUrl(draft) === apiUrl;
  return (
    <>
      <Card>
        <Text style={type.title}>Adresse du serveur</Text>
        <Text style={type.body}>
          Sur un téléphone, utilisez l’adresse IP locale du PC qui héberge l’API, par exemple http://192.168.1.25:8000.
        </Text>
        <TextInput
          accessibilityLabel="Adresse du serveur"
          style={styles.input}
          value={draft}
          onChangeText={setDraft}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          placeholder="http://192.168.1.25:8000"
          placeholderTextColor={colors.inkMuted}
        />
        <ErrorBanner message={connection === "offline" ? error : ""} />
        <Button
          title={checking ? "Connexion en cours" : "Enregistrer et tester"}
          loading={checking}
          disabled={!draft.trim()}
          onPress={() => onConnect(draft)}
        />
      </Card>
      {connection === "online" && (
        <Card>
          <Text style={type.title}>Modèles du serveur</Text>
          {MODELS.map(([key, label]) => (
            <View key={key} style={styles.row}>
              <Text style={type.body}>{label}</Text>
              {status?.[key] ? (
                <Badge label="Disponible" />
              ) : (
                <Badge label="Absent" color={colors.uncertain} background={colors.uncertainSoft} />
              )}
            </View>
          ))}
        </Card>
      )}
    </>
  );
}

const styles = StyleSheet.create({
  input: {
    minHeight: 50,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.md,
    backgroundColor: colors.canvas,
    paddingHorizontal: space.lg,
    fontSize: 15,
    color: colors.ink,
  },
  row: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
});
