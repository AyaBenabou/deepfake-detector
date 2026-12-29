import React, { useState } from "react";
import { StyleSheet, Text, TextInput, View } from "react-native";

import { normalizeBaseUrl } from "../api";
import { Badge, Button, Card, ErrorBanner, ModuleIntro, Segmented } from "../components/ui";
import { colors, space, type } from "../theme";

const MODELS = [
  ["text_ready", "Texte"],
  ["image_ready", "Image"],
  ["audio_ready", "Audio"],
  ["video_ready", "Vidéo"],
];

export function SettingsScreen({ apiUrl, mode, onChangeMode, connection, status, error, onConnect }) {
  const [draft, setDraft] = useState(apiUrl);
  const checking = connection === "checking" && normalizeBaseUrl(draft) === apiUrl;
  return (
    <>
      <ModuleIntro
        label="CONNEXION / SERVEUR"
        title="Réglages"
        body="Configurez le mode d’analyse image et l’adresse du serveur API."
        icon="settings"
      />
      <Card>
        <Text style={type.title}>Mode d’analyse image</Text>
        <Text style={type.body}>
          Local (ONNX) fonctionne hors-ligne sur l’appareil. Serveur (API) utilise DINOv2-Large-RINE ou son fallback ONNX avec explicabilité détaillée.
        </Text>
        <Segmented
          value={mode}
          onChange={onChangeMode}
          options={[
            { value: "local", label: "Local (ONNX)" },
            { value: "server", label: "Serveur (API)" },
          ]}
        />
      </Card>
      <Card>
        <Text style={type.title}>Adresse du serveur</Text>
        <Text style={type.body}>
          Sur un téléphone, utilisez l’adresse IP locale du PC qui héberge l’API, par exemple http://192.168.1.25:8000.
        </Text>
        <TextInput
          nativeID="api-server-address"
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
    minHeight: 56,
    borderWidth: 1,
    borderColor: "#C9D0DE",
    borderRadius: 12,
    backgroundColor: colors.surface,
    paddingHorizontal: space.xl,
    fontSize: 16,
    color: colors.ink,
  },
  row: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingVertical: space.sm,
    borderBottomWidth: 1,
    borderBottomColor: colors.line,
  },
});
