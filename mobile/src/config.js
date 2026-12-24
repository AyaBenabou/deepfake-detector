import { Platform } from "react-native";
import { API_PORT, FALLBACK_LAN_HOST } from "./serverHost";

// Mode par défaut : "local" (inférence embarquée ONNX sur l'appareil, sans serveur).
export const DEFAULT_MODE = "local";

function extractHost(uri) {
  if (!uri || typeof uri !== "string") return null;
  const cleaned = uri.trim().replace(/^[a-z]+:\/\//i, "").split("/")[0];
  const host = cleaned.split(":")[0];
  return host || null;
}

/**
 * Résout automatiquement l'URL du backend FastAPI sans saisie manuelle :
 *   1. Variable EXPO_PUBLIC_API_URL si fournie (déploiement distant)
 *   2. Web : hostname courant du navigateur
 *   3. Natif (dev / Expo) : IP du poste Metro via expo-constants
 *   4. Fallback (APK standalone) : IP LAN détectée par scripts/detect-ip.js
 */
export function resolveApiUrl() {
  const envUrl =
    typeof process !== "undefined" && process.env?.EXPO_PUBLIC_API_URL
      ? process.env.EXPO_PUBLIC_API_URL.trim().replace(/\/+$/, "")
      : "";
  if (envUrl) return envUrl;

  if (Platform.OS === "web" && typeof window !== "undefined" && window.location?.hostname) {
    return `http://${window.location.hostname}:${API_PORT}`;
  }

  try {
    const Constants = require("expo-constants").default;
    const rawHost =
      Constants?.expoConfig?.hostUri ||
      Constants?.expoGoConfig?.debuggerHost ||
      Constants?.manifest2?.extra?.expoClient?.hostUri ||
      Constants?.manifest?.debuggerHost;
    const host = extractHost(rawHost);
    if (host) return `http://${host}:${API_PORT}`;
  } catch {
    // expo-constants indisponible : utilise le fallback LAN
  }

  return `http://${FALLBACK_LAN_HOST}:${API_PORT}`;
}

export const DEFAULT_API_URL = resolveApiUrl();
