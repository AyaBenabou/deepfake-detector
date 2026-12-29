/**
 * Minimal HTTP client for the DeepFake Detector FastAPI backend.
 */

import Constants from "expo-constants";
import { Platform } from "react-native";

const IMAGE_EXTENSIONS = new Set(["jpg", "jpeg", "png", "webp", "bmp"]);
const AUDIO_EXTENSIONS = new Set(["wav", "mp3", "ogg", "opus", "flac", "m4a", "aac"]);
const VIDEO_EXTENSIONS = new Set(["mp4", "mov", "avi"]);

/**
 * In Expo Go, the app is downloaded from the development PC, which also hosts the API:
 * the phone already knows an address of this PC that works. Null in a standalone build.
 */
function detectApiUrl() {
  if (Platform.OS === "web" && typeof window !== "undefined") {
    const host = window.location.hostname;
    const protocol = window.location.protocol === "https:" ? "https" : "http";
    return host ? `${protocol}://${host}:8000` : null;
  }

  const host = Constants.expoConfig?.hostUri?.split(":")[0];
  return host ? `http://${host}:8000` : null;
}

export const DETECTED_API_URL = detectApiUrl();
export const DEFAULT_API_URL =
  DETECTED_API_URL || process.env.EXPO_PUBLIC_API_URL || "http://192.168.1.25:8000";

export function normalizeBaseUrl(rawUrl) {
  return (rawUrl || "").trim().replace(/\/+$/, "");
}

export function detectMediaType(filename, mimeType) {
  const ext = (filename || "").split(".").pop()?.toLowerCase();
  if (ext && IMAGE_EXTENSIONS.has(ext)) return "image";
  if (ext && AUDIO_EXTENSIONS.has(ext)) return "audio";
  if (ext && VIDEO_EXTENSIONS.has(ext)) return "video";
  if ((mimeType || "").startsWith("audio/")) return "audio";
  if ((mimeType || "").startsWith("video/")) return "video";
  return "unknown";
}

const UNREACHABLE = "Impossible de contacter le serveur. Vérifiez l'adresse de l'API et le Wi-Fi.";

/** FastAPI returns a string for our own errors and a list for schema errors. */
function errorMessage(payload, status) {
  return typeof payload?.detail === "string" ? payload.detail : `Erreur serveur (${status})`;
}

async function requestJson(baseUrl, path, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    let response;
    let payload;
    try {
      response = await fetch(`${normalizeBaseUrl(baseUrl)}${path}`, {
        ...options,
        signal: controller.signal,
      });
      payload = await response.json().catch(() => null);
    } catch {
      throw new Error(controller.signal.aborted ? "Le serveur met trop de temps à répondre." : UNREACHABLE);
    }
    if (!response.ok) throw new Error(errorMessage(payload, response.status));
    if (!payload) {
      throw new Error(
        controller.signal.aborted ? "Le serveur met trop de temps à répondre." : "Réponse illisible du serveur."
      );
    }
    return payload;
  } finally {
    clearTimeout(timer);
  }
}

export function fetchServerStatus(baseUrl) {
  return requestJson(baseUrl, "/api/status", { method: "GET" }, 10000);
}

export function analyzeText(baseUrl, text) {
  return requestJson(
    baseUrl,
    "/api/text/analyze",
    {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ text }),
    },
    60000
  );
}

export function analyzeMedia(baseUrl, asset) {
  const url = `${normalizeBaseUrl(baseUrl)}/api/analyze`;
  const formData = new FormData();
  if (Platform.OS === "web") {
    if (!asset.file) {
      return Promise.reject(new Error("Impossible de lire le fichier sélectionné dans le navigateur."));
    }
    formData.append("file", asset.file, asset.name || "media");
  } else {
    formData.append("file", {
      uri: asset.uri,
      name: asset.name || "media",
      type: asset.mimeType || "application/octet-stream",
    });
  }

  // Use native XMLHttpRequest instead of Expo SDK 58's WinterCG fetch:
  // expo/fetch rejects React Native { uri, name, type } FormData parts
  // ("Unsupported FormDataPart"), whereas XMLHttpRequest streams local files
  // directly from disk via Android OkHttp / iOS NSURLSession.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.setRequestHeader("Accept", "application/json");
    // iOS gives up after 60 s without an answer unless told otherwise; a video can take longer.
    xhr.timeout = 300000;

    xhr.onload = () => {
      let payload = {};
      try {
        payload = xhr.responseText ? JSON.parse(xhr.responseText) : {};
      } catch {
        payload = {};
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(payload);
      } else {
        reject(new Error(errorMessage(payload, xhr.status)));
      }
    };

    xhr.onerror = () => {
      reject(new Error(UNREACHABLE));
    };

    xhr.ontimeout = () => {
      reject(new Error("Délai dépassé pendant l'analyse."));
    };

    xhr.send(formData);
  });
}
