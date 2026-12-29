import React from "react";
import { Alert, Text, View } from "react-native";

import { HistoryRow } from "../components/HistoryRow";
import { Button, Card, EmptyState } from "../components/ui";
import { MAX_HISTORY } from "../storage";
import { space, type } from "../theme";

export function HistoryScreen({ history, onOpen, onClear, onNavigate }) {
  function confirmClear() {
    Alert.alert("Effacer l’historique ?", "Toutes les analyses enregistrées sur ce téléphone seront supprimées.", [
      { text: "Annuler", style: "cancel" },
      { text: "Effacer", style: "destructive", onPress: onClear },
    ]);
  }

  if (!history.length) {
    return (
      <EmptyState title="Aucune analyse" body="Chaque résultat est gardé ici, sur votre téléphone.">
        <Button title="Analyser un texte" onPress={() => onNavigate("text")} />
      </EmptyState>
    );
  }
  return (
    <>
      <View style={{ gap: space.xs }}>
        <Text style={type.display}>Historique</Text>
        <Text style={type.body}>Les {MAX_HISTORY} dernières analyses sont gardées sur ce téléphone.</Text>
      </View>
      <Card>
        {history.map((entry, index) => (
          <HistoryRow key={entry.id} first={index === 0} entry={entry} onPress={() => onOpen(entry)} />
        ))}
      </Card>
      <Button title="Effacer l’historique" variant="danger" onPress={confirmClear} />
    </>
  );
}
