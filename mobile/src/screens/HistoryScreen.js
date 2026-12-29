import React, { useState } from "react";
import { StyleSheet, Text, View } from "react-native";

import { HistoryRow } from "../components/HistoryRow";
import { Button, Card, EmptyState, ModuleIntro } from "../components/ui";
import { MAX_HISTORY } from "../storage";
import { colors, space, type } from "../theme";

export function HistoryScreen({ history, onOpen, onClear, onNavigate }) {
  const [confirming, setConfirming] = useState(false);

  function confirmClear() {
    setConfirming(true);
  }

  if (!history.length) {
    return (
      <>
        <ModuleIntro
          label={`ARCHIVE / ${String(MAX_HISTORY).padStart(2, "0")}`}
          title="Historique"
          body={`Les ${MAX_HISTORY} dernières analyses sont gardées sur ce téléphone.`}
          icon="history"
        />
        <EmptyState title="Aucune analyse" body="Chaque résultat est gardé ici, sur votre téléphone.">
          <Button title="Choisir un module" onPress={() => onNavigate("home")} />
        </EmptyState>
      </>
    );
  }
  return (
    <>
      <ModuleIntro
        label={`ARCHIVE / ${String(MAX_HISTORY).padStart(2, "0")}`}
        title="Historique"
        body={`Les ${MAX_HISTORY} dernières analyses sont gardées sur ce téléphone.`}
        icon="history"
      />
      <Card>
        {history.map((entry, index) => (
          <HistoryRow key={entry.id} first={index === 0} entry={entry} onPress={() => onOpen(entry)} />
        ))}
      </Card>
      {confirming ? (
        <Card style={styles.confirmation}>
          <View style={styles.confirmationMark}>
            <Text style={styles.confirmationMarkText}>!</Text>
          </View>
          <View style={styles.confirmationCopy}>
            <Text style={type.heading}>Effacer {history.length} analyse{history.length > 1 ? "s" : ""} ?</Text>
            <Text style={type.body}>Cette action supprimera définitivement les résultats enregistrés sur ce téléphone.</Text>
          </View>
          <Button title="Garder l’historique" variant="secondary" onPress={() => setConfirming(false)} />
          <Button
            title="Confirmer la suppression"
            variant="danger"
            onPress={() => {
              onClear();
              setConfirming(false);
            }}
          />
        </Card>
      ) : (
        <Button title="Effacer l’historique" variant="danger" onPress={confirmClear} />
      )}
    </>
  );
}

const styles = StyleSheet.create({
  confirmation: { borderColor: colors.aiSoft, backgroundColor: colors.surface },
  confirmationMark: {
    width: 42,
    height: 42,
    alignItems: "center",
    justifyContent: "center",
    borderRadius: 14,
    backgroundColor: colors.aiSoft,
  },
  confirmationMarkText: { fontSize: 23, lineHeight: 28, fontWeight: "700", color: colors.ai },
  confirmationCopy: { gap: space.xs },
});
