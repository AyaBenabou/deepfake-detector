import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Animated,
  BackHandler,
  Easing,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { StatusBar } from "expo-status-bar";
import { SafeAreaProvider, useSafeAreaInsets } from "react-native-safe-area-context";

import { DEFAULT_API_URL, DETECTED_API_URL, fetchServerStatus, normalizeBaseUrl } from "./src/api";
import { DEFAULT_MODE } from "./src/config";
import { ShieldMark } from "./src/components/BrandGraphics";
import { Icon } from "./src/components/Icon";
import { ResultView } from "./src/components/ResultView";
import { useReducedMotion } from "./src/components/ui";
import { HistoryScreen } from "./src/screens/HistoryScreen";
import { HomeScreen } from "./src/screens/HomeScreen";
import { MediaScreen } from "./src/screens/MediaScreen";
import { SettingsScreen } from "./src/screens/SettingsScreen";
import { TextScreen } from "./src/screens/TextScreen";
import { MAX_HISTORY, createEntry, loadState, saveState } from "./src/storage";
import { colors, space } from "./src/theme";

const SCREEN_TITLES = {
  home: "SynthScan",
  text: "Analyse du texte",
  media: "Analyse multimédia",
  history: "Historique",
};

/** Screens stay mounted when hidden, so a draft or a running analysis survives navigation. */
function Page({ visible, scrollRef, children }) {
  const entrance = useRef(new Animated.Value(0)).current;
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    entrance.stopAnimation();
    if (reducedMotion) {
      entrance.setValue(visible ? 1 : 0);
      return undefined;
    }
    if (!visible) {
      entrance.setValue(0);
      return undefined;
    }
    entrance.setValue(0);
    const animation = Animated.timing(entrance, {
      toValue: 1,
      duration: 360,
      easing: Easing.out(Easing.cubic),
      useNativeDriver: Platform.OS !== "web",
    });
    animation.start();
    return () => animation.stop();
  }, [entrance, reducedMotion, visible]);

  const translateY = entrance.interpolate({ inputRange: [0, 1], outputRange: [18, 0] });

  return (
    <Animated.ScrollView
      ref={scrollRef}
      style={[!visible && styles.hidden, { opacity: entrance, transform: [{ translateY }] }]}
      contentContainerStyle={styles.page}
      keyboardShouldPersistTaps="handled"
    >
      {children}
    </Animated.ScrollView>
  );
}

function Main({ initialState }) {
  const insets = useSafeAreaInsets();
  const [tab, setTab] = useState("home");
  const [mediaType, setMediaType] = useState(null);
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
      else if (tab !== "home") {
        setMediaType(null);
        setTab("home");
      } else return false;
      return true;
    });
    return () => subscription.remove();
  }, [overlay, tab]);

  const addResult = useCallback((title, result) => {
    setHistory((previous) => [createEntry(title, result), ...previous].slice(0, MAX_HISTORY));
  }, []);

  function navigate(target, selectedMediaType = null) {
    if (target === "settings") {
      setOverlay({ type: "settings" });
      return;
    }
    setOverlay(null);
    setMediaType(target === "media" ? selectedMediaType || null : null);
    setTab(target);
  }

  function handleConnect(draft) {
    const url = normalizeBaseUrl(draft);
    if (url === apiUrl) connect(url);
    else setApiUrl(url);
  }

  const openEntry = (entry) => setOverlay({ type: "result", entry });
  const overlayTitle = overlay?.type === "settings" ? "Réglages" : "Résultat";
  const screenTitle =
    tab === "media" && mediaType
      ? { image: "Analyse d’image", audio: "Analyse audio", video: "Analyse vidéo" }[mediaType]
      : SCREEN_TITLES[tab];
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
            <ShieldMark small />
            <Text style={[styles.brand, styles.headerTitle]}>{overlayTitle}</Text>
          </>
        ) : (
          <>
            {tab !== "home" && (
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Retour à l’accueil"
                onPress={() => {
                  setMediaType(null);
                  setTab("home");
                }}
                style={styles.iconButton}
              >
                <Icon name="back" color={colors.ink} size={20} />
              </Pressable>
            )}
            <ShieldMark small />
            <Text style={[styles.brand, styles.headerTitle]} numberOfLines={1}>
              {screenTitle}
            </Text>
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
            mode={mode}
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
            mode={mode}
            onChangeMode={setMode}
            status={status}
            mediaType={mediaType}
            onNavigate={navigate}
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
    </KeyboardAvoidingView>
  );
}

function SplashScreen() {
  const reveal = useRef(new Animated.Value(0)).current;
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    if (reducedMotion) {
      reveal.setValue(1);
      return undefined;
    }
    const animation = Animated.sequence([
      Animated.timing(reveal, {
        toValue: 1,
        duration: 620,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: Platform.OS !== "web",
      }),
      Animated.delay(130),
      Animated.timing(reveal, {
        toValue: 0.92,
        duration: 120,
        useNativeDriver: Platform.OS !== "web",
      }),
      Animated.spring(reveal, {
        toValue: 1,
        friction: 5,
        tension: 110,
        useNativeDriver: Platform.OS !== "web",
      }),
    ]);
    animation.start();
    return () => animation.stop();
  }, [reveal, reducedMotion]);

  const scale = reveal.interpolate({ inputRange: [0, 1], outputRange: [0.76, 1] });
  const copyOpacity = reveal.interpolate({ inputRange: [0, 0.55, 1], outputRange: [0, 0, 1] });
  const copyOffset = reveal.interpolate({ inputRange: [0, 1], outputRange: [8, 0] });

  return (
    <View style={styles.splash}>
      <Animated.View style={[styles.splashMark, { opacity: reveal, transform: [{ scale }] }]}>
        <ShieldMark />
      </Animated.View>
      <Animated.Text style={[styles.splashTitle, { opacity: copyOpacity, transform: [{ translateY: copyOffset }] }]}>
        SynthScan
      </Animated.Text>
      <Animated.Text style={[styles.splashSubtitle, { opacity: copyOpacity, transform: [{ translateY: copyOffset }] }]}>
        Vérifiez l’authenticité de vos contenus
      </Animated.Text>
      <ActivityIndicator style={styles.splashLoader} color={colors.accent} size="small" />
    </View>
  );
}

export default function App() {
  const [initialState, setInitialState] = useState(null);
  useEffect(() => {
    let active = true;
    let timer;
    const startedAt = Date.now();
    loadState().then((state) => {
      const remaining = Math.max(0, 1200 - (Date.now() - startedAt));
      timer = setTimeout(() => {
        if (active) setInitialState(state);
      }, remaining);
    });
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, []);
  return (
    <SafeAreaProvider>
      {initialState ? <Main initialState={initialState} /> : <SplashScreen />}
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  app: { flex: 1, backgroundColor: colors.canvas },
  splash: { flex: 1, alignItems: "center", justifyContent: "center", backgroundColor: colors.canvas, padding: space.xl },
  splashMark: { marginBottom: space.lg },
  splashTitle: { fontSize: 24, lineHeight: 32, fontWeight: "800", letterSpacing: -0.5, color: colors.ink },
  splashSubtitle: { marginTop: space.xs, textAlign: "center", fontSize: 15, lineHeight: 22, color: colors.inkMuted },
  splashLoader: { marginTop: space.xl },
  hidden: { display: "none" },
  header: {
    flexDirection: "row",
    alignItems: "center",
    minHeight: 64,
    paddingHorizontal: space.lg,
    gap: space.md,
    backgroundColor: colors.surface,
    borderBottomWidth: 1,
    borderBottomColor: colors.line,
  },
  headerTitle: { flex: 1 },
  brand: { fontSize: 17, fontWeight: "700", color: colors.ink, letterSpacing: -0.2 },
  iconButton: {
    width: 44,
    height: 44,
    alignItems: "center",
    justifyContent: "center",
    borderRadius: 12,
    backgroundColor: colors.canvas,
  },
  content: { flex: 1 },
  page: {
    width: "100%",
    maxWidth: 560,
    alignSelf: "center",
    paddingHorizontal: space.lg,
    paddingTop: space.lg,
    paddingBottom: space.xxl,
    gap: space.md,
  },
});
