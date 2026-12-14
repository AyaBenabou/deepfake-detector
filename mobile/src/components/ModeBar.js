import React from "react";
import { Pressable, StyleSheet, Text, TextInput, View } from "react-native";

export default function ModeBar({ mode, onChangeMode, apiUrl, onChangeUrl, status, onTest }) {
  return (
    <View style={styles.box}>
      <View style={styles.switchRow}>
        <Pressable
          style={[styles.tab, mode === "local" && styles.tabActive]}
          onPress={() => onChangeMode("local")}
        >
          <Text style={[styles.tabText, mode === "local" && styles.tabTextActive]}>
            Local (appareil)
          </Text>
        </Pressable>

        <Pressable
          style={[styles.tab, mode === "server" && styles.tabActive]}
          onPress={() => onChangeMode("server")}
        >
          <Text style={[styles.tabText, mode === "server" && styles.tabTextActive]}>
            Serveur (API)
          </Text>
        </Pressable>
      </View>

      {mode === "local" ? (
        <Text style={styles.localNote}>
          Image : 100 % local (ONNX hors-ligne) · Vidéo &amp; Audio : utilisez Serveur (API).
        </Text>
      ) : (
        <View style={styles.serverBox}>
          <View style={styles.inputRow}>
            <TextInput
              style={styles.input}
              value={apiUrl}
              onChangeText={onChangeUrl}
              placeholder="https://mon-serveur-api.com"
              autoCapitalize="none"
              autoCorrect={false}
            />
            <Pressable style={styles.testBtn} onPress={onTest}>
              <Text style={styles.testBtnText}>Tester</Text>
            </Pressable>
          </View>
          {status && (
            <Text style={[styles.status, status.ok ? styles.ok : styles.ko]}>
              {status.message}
            </Text>
          )}
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  box: {
    backgroundColor: "#f8fafc",
    borderWidth: 1,
    borderColor: "#e2e8f0",
    borderRadius: 10,
    padding: 12,
    marginBottom: 16,
    gap: 10,
  },
  switchRow: {
    flexDirection: "row",
    backgroundColor: "#e2e8f0",
    borderRadius: 8,
    padding: 3,
    gap: 4,
  },
  tab: {
    flex: 1,
    paddingVertical: 8,
    borderRadius: 6,
    alignItems: "center",
  },
  tabActive: { backgroundColor: "#0f172a" },
  tabText: { fontSize: 13, fontWeight: "600", color: "#334155" },
  tabTextActive: { color: "#fff" },
  localNote: { fontSize: 12, color: "#15803d" },
  serverBox: { gap: 8 },
  inputRow: { flexDirection: "row", gap: 8 },
  input: {
    flex: 1,
    backgroundColor: "#fff",
    borderWidth: 1,
    borderColor: "#cbd5e1",
    borderRadius: 6,
    paddingHorizontal: 10,
    paddingVertical: 8,
    fontSize: 13,
  },
  testBtn: {
    backgroundColor: "#0f172a",
    borderRadius: 6,
    paddingHorizontal: 12,
    justifyContent: "center",
  },
  testBtnText: { color: "#fff", fontWeight: "600", fontSize: 13 },
  status: { fontSize: 12 },
  ok: { color: "#15803d" },
  ko: { color: "#b91c1c" },
});
