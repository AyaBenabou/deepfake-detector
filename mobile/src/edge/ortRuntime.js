/**
 * Safe, Expo-Go-compatible ONNX Runtime loader.
 *
 * - On Web: loads `onnxruntime-web` (WASM, works without compiling an APK).
 * - On Native APK / Expo Dev Client: loads `onnxruntime-react-native` if present.
 * - Inside Expo Go: returns `null` cleanly instead of crashing the app.
 */

import { Platform } from "react-native";

let cachedOrt = undefined;

export function getOrt() {
  if (cachedOrt !== undefined) return cachedOrt;
  try {
    if (Platform.OS === "web") {
      // eslint-disable-next-line global-require
      cachedOrt = require("onnxruntime-web");
    } else {
      // eslint-disable-next-line global-require
      const mod = require("onnxruntime-react-native");
      cachedOrt = mod?.InferenceSession ? mod : null;
    }
  } catch {
    cachedOrt = null;
  }
  return cachedOrt;
}

export function isOnnxEdgeSupported() {
  return getOrt() !== null;
}

export async function resolveBundledAssetUri(moduleRef) {
  // eslint-disable-next-line global-require
  const { Asset } = require("expo-asset");
  const asset = Asset.fromModule(moduleRef);
  await asset.downloadAsync();
  const uri = asset.localUri || asset.uri;
  if (!uri) throw new Error("Impossible de résoudre l'asset ONNX local.");
  return Platform.OS === "android" && uri.startsWith("file://") ? uri.slice("file://".length) : uri;
}
