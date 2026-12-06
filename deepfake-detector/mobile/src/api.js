/**
 * Minimal HTTP client for the DeepFake Detector FastAPI backend.
 */

const AUDIO_EXTENSIONS = new Set(["wav", "mp3", "ogg", "opus", "flac", "m4a", "aac"]);
const VIDEO_EXTENSIONS = new Set(["mp4", "mov", "avi"]);

export const DEFAULT_API_URL = "http://192.168.20.96:8000";

export function normalizeBaseUrl(rawUrl) {
  return (rawUrl || "").trim().replace(/\/+$/, "");
}

export function detectMediaType(filename, mimeType) {
  const ext = (filename || "").split(".").pop()?.toLowerCase();
  if (ext && AUDIO_EXTENSIONS.has(ext)) return "audio";
  if (ext && VIDEO_EXTENSIONS.has(ext)) return "video";
  if ((mimeType || "").startsWith("audio/")) return "audio";
  if ((mimeType || "").startsWith("video/")) return "video";
  return "unknown";
}

export async function fetchServerStatus(baseUrl) {
  const url = `${normalizeBaseUrl(baseUrl)}/api/status`;
  const response = await fetch(url, { method: "GET" });
  if (!response.ok) {
    throw new Error(`Serveur inaccessible (${response.status})`);
  }
  return response.json();
}

export function analyzeMedia(baseUrl, asset) {
  const url = `${normalizeBaseUrl(baseUrl)}/api/analyze`;
  const formData = new FormData();
  formData.append("file", {
    uri: asset.uri,
    name: asset.name || "media",
    type: asset.mimeType || "application/octet-stream",
  });

  // Use native XMLHttpRequest instead of Expo SDK 58's WinterCG fetch:
  // expo/fetch rejects React Native { uri, name, type } FormData parts
  // ("Unsupported FormDataPart"), whereas XMLHttpRequest streams local files
  // directly from disk via Android OkHttp / iOS NSURLSession.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.setRequestHeader("Accept", "application/json");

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
        reject(new Error(payload.detail || `Erreur serveur (${xhr.status})`));
      }
    };

    xhr.onerror = () => {
      reject(new Error("Impossible de contacter le serveur. Vérifiez l'IP API et le Wi-Fi."));
    };

    xhr.ontimeout = () => {
      reject(new Error("Délai dépassé pendant l'analyse."));
    };

    xhr.send(formData);
  });
}
