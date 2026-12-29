import React, { useCallback, useEffect, useRef, useState } from "react";
import { BackHandler, KeyboardAvoidingView, Platform, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { StatusBar } from "expo-status-bar";
import { SafeAreaProvider, useSafeAreaInsets } from "react-native-safe-area-context";

import { DEFAULT_API_URL, DETECTED_API_URL, fetchServerStatus, normalizeBaseUrl } from "./src/api";
import { DEFAULT_MODE } from "./src/config";
import { Icon } from "./src/components/Icon";
import { ResultView } from "./src/components/ResultView";
import { HistoryScreen } from "./src/screens/HistoryScreen";
import { HomeScreen } from "./src/screens/HomeScreen";
import { MediaScreen } from "./src/screens/MediaScreen";
import { SettingsScreen } from "./src/screens/SettingsScreen";
import { TextScreen } from "./src/screens/TextScreen";
import { MAX_HISTORY, createEntry, loadState, saveState } from "./src/storage";
import { colors, space } from "./src/theme";

const TABS = [
  { key: "home", label: "Accueil" },
  { key: "text", label: "Texte" },
  { key: "media", label: "Média" },
  { key: "history", label: "Historique" },
];

/** Screens stay mounted when hidden, so a draft or a running analysis survives navigation. */
function Page({ visible, scrollRef, children }) {
  return (
    <ScrollView
      ref={scrollRef}
      style={!visible && styles.hidden}
      contentContainerStyle={styles.page}
      keyboardShouldPersistTaps="handled"
    >
      {children}
    </ScrollView>
  );
}

function Main({ initialState }) {
  const insets = useSafeAreaInsets();
  const [tab, setTab] = useState("home");
  const [overlay, setOverlay] = useState(null);
  const [apiUrl, setApiUrl] = useState(initialState.apiUrl || DEFAULT_API_URL);
  const [mode, setMode] = useState(initialState.mode || DEFAULT_MODE);
  const [history, setHistory] = useState(initialState.history || []);
  const [connection, setConnection] = useState("checking");
  const [status, setStatus] = useState(null);
  const [connectionError, setConnectionError] = useState("");
  const latestCheck = useRef(0);
  const firstConnect = useRef(true);
  const textScroll = useRef(null);
  const mediaScroll = useRef(null);

  const connect = useCallback(async (url, preferDetected = false) => {
    const check = ++latestCheck.current;
    setConnection("checking");
    const fallback =
      DETECTED_API_URL && DETECTED_API_URL !== url ? fetchServerStatus(DETECTED_API_URL).catch(() => null) : null;
    if (preferDetected && fallback) {
      const found = await fallback;
      if (check !== latestCheck.current) return;
      if (found) {
        setApiUrl(DETECTED_API_URL);
        setStatus(found);
        setConnection("online");
        return;
      }
    }
    try {
      const data = await fetchServerStatus(url);
      if (check !== latestCheck.current) return;
      setStatus(data);
      setConnection("online");
    } catch (err) {
      const found = await fallback;
      if (check !== latestCheck.current) return;
      if (found) {
        setApiUrl(DETECTED_API_URL);
        return;
      }
      setStatus(null);
      setConnectionError(err.message);
      setConnection("offline");
    }
  }, []);

  useEffect(() => {
    const preferDetected = firstConnect.current;
    firstConnect.current = false;
    connect(apiUrl, preferDetected);
  }, [apiUrl, connect]);

  const firstRender = useRef(true);
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    saveState({ apiUrl, mode, history });
  }, [apiUrl, mode, history]);

  useEffect(() => {
    const subscription = BackHandler.addEventListener("hardwareBackPress", () => {
      if (overlay) setOverlay(null);
      else if (tab !== "home") setTab("home");
      else return false;
      return true;
    });
    return () => subscription.remove();
  }, [overlay, tab]);

  const addResult = useCallback((title, result) => {
    setHistory((previous) => [createEntry(title, result), ...previous].slice(0, MAX_HISTORY));
  }, []);

  function navigate(target) {
    setOverlay(null);
    setTab(target);
  }

  function handleConnect(draft) {
    const url = normalizeBaseUrl(draft);
    if (url === apiUrl) connect(url);
    else setApiUrl(url);
  }

  const openEntry = (entry) => setOverlay({ type: "result", entry });
  const overlayTitle = overlay?.type === "settings" ? "Réglages" : "Résultat";
  const shows = (key) => !overlay && tab === key;

  return (
    <KeyboardAvoidingView
      style={[styles.app, { paddingTop: insets.top, paddingLeft: insets.left, paddingRight: insets.right }]}
      behavior={Platform.OS === "ios" ? "padding" : "height"}
    >
      <StatusBar style="dark" />
      <View style={styles.header}>
        {overlay ? (
          <>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Retour"
              onPress={() => setOverlay(null)}
              style={styles.iconButton}
            >
              <Icon name="back" color={colors.ink} size={20} />
            </Pressable>
            <Text style={styles.headerTitle}>{overlayTitle}</Text>
          </>
        ) : (
          <>
            <Text style={styles.brand}>SynthScan</Text>
            <View style={[styles.dot, { backgroundColor: connection === "online" ? "#2E9E6B" : connection === "offline" ? colors.ai : "#D9A93A" }]} />
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Réglages"
              onPress={() => setOverlay({ type: "settings" })}
              style={styles.iconButton}
            >
              <Icon name="settings" color={colors.ink} size={20} />
            </Pressable>
          </>
        )}
      </View>

      <View style={styles.content}>
        <Page visible={shows("home")}>
          <HomeScreen history={history} connection={connection} mode={mode} onNavigate={navigate} onOpen={openEntry} />
        </Page>
        <Page visible={shows("text")} scrollRef={textScroll}>
          <TextScreen
            apiUrl={apiUrl}
            limits={status?.text_limits}
            onResult={addResult}
            scrollToTop={() => textScroll.current?.scrollTo({ y: 0, animated: false })}
          />
        </Page>
        <Page visible={shows("media")} scrollRef={mediaScroll}>
          <MediaScreen
            apiUrl={apiUrl}
            mode={mode}
            onChangeMode={setMode}
            status={status}
            onResult={addResult}
            scrollToTop={() => mediaScroll.current?.scrollTo({ y: 0, animated: false })}
          />
        </Page>
        <Page visible={shows("history")}>
          <HistoryScreen history={history} onOpen={openEntry} onClear={() => setHistory([])} onNavigate={navigate} />
        </Page>
        {overlay && (
          <Page visible>
            {overlay.type === "settings" ? (
              <SettingsScreen
                key={apiUrl}
                apiUrl={apiUrl}
                mode={mode}
                onChangeMode={setMode}
                connection={connection}
                status={status}
                error={connectionError}
                onConnect={handleConnect}
              />
            ) : (
              <ResultView result={overlay.entry.result} />
            )}
          </Page>
        )}
      </View>

      {!overlay && (
        <View style={[styles.tabBar, { paddingBottom: Math.max(insets.bottom, space.sm) }]}>
          {TABS.map(({ key, label }) => {
            const active = tab === key;
            const color = active ? colors.accent : colors.inkMuted;
            return (
              <Pressable key={key} accessibilityRole="tab" accessibilityState={{ selected: active }} onPress={() => navigate(key)} style={styles.tab}>
                <Icon name={key} color={color} size={22} />
                <Text style={[styles.tabLabel, { color }]}>{label}</Text>
              </Pressable>
            );
          })}
        </View>
      )}
    </KeyboardAvoidingView>
  );
}

export default function App() {
  const [initialState, setInitialState] = useState(null);
  useEffect(() => {
    loadState().then(setInitialState);
  }, []);
  return <SafeAreaProvider>{initialState ? <Main initialState={initialState} /> : <View style={styles.app} />}</SafeAreaProvider>;
}

const styles = StyleSheet.create({
  app: { flex: 1, backgroundColor: colors.canvas },
  hidden: { display: "none" },
  header: {
    flexDirection: "row",
    alignItems: "center",
    minHeight: 56,
    paddingHorizontal: space.lg,
    gap: space.sm,
    backgroundColor: colors.surface,
    borderBottomWidth: 1,
    borderBottomColor: colors.line,
  },
  brand: { flex: 1, fontSize: 18, fontWeight: "700", color: colors.ink },
  headerTitle: { fontSize: 17, fontWeight: "700", color: colors.ink },
  dot: { width: 9, height: 9, borderRadius: 5 },
  iconButton: { width: 44, height: 44, alignItems: "center", justifyContent: "center" },
  content: { flex: 1 },
  page: { padding: space.lg, paddingBottom: space.xxl, gap: space.lg, maxWidth: 560, width: "100%", alignSelf: "center" },
  tabBar: {
    flexDirection: "row",
    backgroundColor: colors.surface,
    borderTopWidth: 1,
    borderTopColor: colors.line,
    paddingTop: space.sm,
  },
  tab: { flex: 1, alignItems: "center", gap: 3, minHeight: 44 },
  tabLabel: { fontSize: 11, fontWeight: "700" },
});
