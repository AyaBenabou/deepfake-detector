import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  BackHandler,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { StatusBar } from "expo-status-bar";
import { SafeAreaProvider, useSafeAreaInsets } from "react-native-safe-area-context";

import { DEFAULT_API_URL, DETECTED_API_URL, fetchServerStatus, normalizeBaseUrl } from "./src/api";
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

/** Screens stay mounted when hidden, so a draft or a running analysis survives a tab change. */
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
  // Page shown above the tabs: { type: "settings" } or { type: "result", entry }.
  const [overlay, setOverlay] = useState(null);
  const [apiUrl, setApiUrl] = useState(initialState.apiUrl || DEFAULT_API_URL);
  const [history, setHistory] = useState(initialState.history || []);
  const [connection, setConnection] = useState("checking");
  const [status, setStatus] = useState(null);
  const [connectionError, setConnectionError] = useState("");
  const latestCheck = useRef(0);
  const textScroll = useRef(null);
  const mediaScroll = useRef(null);

  const connect = useCallback(async (url) => {
    const check = ++latestCheck.current;
    setConnection("checking");
    // The saved address stops working when the PC changes network: try the detected one as well.
    const fallback =
      DETECTED_API_URL && DETECTED_API_URL !== url ? fetchServerStatus(DETECTED_API_URL).catch(() => null) : null;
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
    connect(apiUrl);
  }, [apiUrl, connect]);

  const firstRender = useRef(true);
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    saveState({ apiUrl, history });
  }, [apiUrl, history]);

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
    if (target === "settings") {
      setOverlay({ type: "settings" });
      return;
    }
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
            <Text style={[styles.brand, styles.headerTitle]}>{overlayTitle}</Text>
          </>
        ) : (
          <>
            <Text style={[styles.brand, styles.headerTitle]}>DeepFake Detector</Text>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Réglages"
              onPress={() => navigate("settings")}
              style={styles.iconButton}
            >
              <Icon name="settings" color={colors.ink} size={20} />
            </Pressable>
          </>
        )}
      </View>

      <View style={styles.content}>
        <Page visible={shows("home")}>
          <HomeScreen
            history={history}
            connection={connection}
            status={status}
            onNavigate={navigate}
            onOpen={openEntry}
          />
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
            status={status}
            onResult={addResult}
            scrollToTop={() => mediaScroll.current?.scrollTo({ y: 0, animated: false })}
          />
        </Page>
        <Page visible={shows("history")}>
          <HistoryScreen
            history={history}
            onOpen={openEntry}
            onClear={() => setHistory([])}
            onNavigate={navigate}
          />
        </Page>
        {overlay && (
          <Page visible>
            {overlay.type === "settings" ? (
              <SettingsScreen
                key={apiUrl}
                apiUrl={apiUrl}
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

      <View style={[styles.tabBar, { paddingBottom: Math.max(insets.bottom, space.sm) }]}>
        {TABS.map(({ key, label }) => {
          const selected = tab === key;
          const color = selected ? colors.accent : colors.inkMuted;
          return (
            <Pressable
              key={key}
              accessibilityRole="tab"
              accessibilityState={{ selected }}
              onPress={() => navigate(key)}
              style={styles.tab}
            >
              <View style={[styles.tabIcon, selected && styles.tabIconSelected]}>
                <Icon name={key} color={color} size={20} />
              </View>
              <Text style={[styles.tabLabel, { color }]} numberOfLines={1}>
                {label}
              </Text>
            </Pressable>
          );
        })}
      </View>
    </KeyboardAvoidingView>
  );
}

export default function App() {
  const [initialState, setInitialState] = useState(null);
  useEffect(() => {
    loadState().then(setInitialState);
  }, []);
  return (
    <SafeAreaProvider>
      {initialState ? (
        <Main initialState={initialState} />
      ) : (
        <View style={styles.splash}>
          <ActivityIndicator color={colors.accent} />
        </View>
      )}
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  app: { flex: 1, backgroundColor: colors.canvas },
  splash: { flex: 1, alignItems: "center", justifyContent: "center", backgroundColor: colors.canvas },
  hidden: { display: "none" },
  header: { flexDirection: "row", alignItems: "center", minHeight: 56, paddingHorizontal: space.lg, gap: space.sm },
  headerTitle: { flex: 1 },
  brand: { fontSize: 17, fontWeight: "700", color: colors.ink },
  iconButton: { width: 44, height: 44, alignItems: "center", justifyContent: "center" },
  content: { flex: 1 },
  page: {
    width: "100%",
    maxWidth: 640,
    alignSelf: "center",
    paddingHorizontal: space.lg,
    paddingTop: space.sm,
    paddingBottom: space.xxl,
    gap: space.lg,
  },
  tabBar: {
    flexDirection: "row",
    backgroundColor: colors.surface,
    borderTopWidth: 1,
    borderTopColor: colors.line,
    paddingTop: space.sm,
  },
  tab: { flex: 1, alignItems: "center", gap: 2, minHeight: 48 },
  tabIcon: { paddingHorizontal: 16, paddingVertical: 4, borderRadius: 14 },
  tabIconSelected: { backgroundColor: colors.accentSoft },
  tabLabel: { fontSize: 12, fontWeight: "600" },
});
