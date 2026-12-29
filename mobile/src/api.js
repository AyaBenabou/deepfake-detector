/**
 * Client HTTP pour l'API FastAPI SynthScan (texte, image, audio et vidéo).
 * Compatible Web, Expo Go et APK standalone via resolveApiUrl().
 */

import { Platform } from "react-native";
import { resolveApiUrl } from "./config";

const IMAGE_EXTENSIONS = new Set(["jpg", "jpeg", "png", "webp", "bmp", "heic"]);
const AUDIO_EXTENSIONS = new Set(["wav", "mp3", "ogg", "opus", "flac", "m4a", "aac", "amr"]);
const VIDEO_EXTENSIONS = new Set(["mp4", "mov", "avi", "mkv", "webm", "3gp"]);

export const DETECTED_API_URL = resolveApiUrl();
export const DEFAULT_API_URL = DETECTED_API_URL;

export function normalizeBaseUrl(rawUrl) {
  return (rawUrl || "").trim().replace(/\/+$/, "");
}

export function detectMediaType(filename, mimeType) {
  const ext = (filename || "").split(".").pop()?.toLowerCase();
  if (ext && IMAGE_EXTENSIONS.has(ext)) return "image";
  if (ext && AUDIO_EXTENSIONS.has(ext)) return "audio";
  if (ext && VIDEO_EXTENSIONS.has(ext)) return "video";
  if ((mimeType || "").startsWith("image/")) return "image";
  if ((mimeType || "").startsWith("audio/")) return "audio";
  if ((mimeType || "").startsWith("video/")) return "video";
  return "unknown";
}

const UNREACHABLE = "Impossible de contacter le serveur. Vérifiez l'adresse de l'API et le Wi-Fi.";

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

export function checkHealth(baseUrl) {
  return requestJson(baseUrl, "/health", { method: "GET" }, 10000);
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
  ).then((data) => ({ ...data, execution: "serveur" }));
}

export async function analyzeMedia(baseUrl, asset) {
  const url = `${normalizeBaseUrl(baseUrl)}/api/analyze`;
  const formData = new FormData();

  if (Platform.OS === "web") {
    const blob = asset.file || (await (await fetch(asset.uri)).blob());
    formData.append("file", blob, asset.name || "media");
  } else {
    formData.append("file", {
      uri: asset.uri,
      name: asset.name || "media",
      type: asset.mimeType || "application/octet-stream",
    });
  }

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.setRequestHeader("Accept", "application/json");
    xhr.timeout = 300000;

    xhr.onload = () => {
      let payload = {};
      try {
        payload = xhr.responseText ? JSON.parse(xhr.responseText) : {};
      } catch {
        payload = {};
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve({ ...payload, execution: "serveur" });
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

export { analyzeMedia as analyzeFile };
