/**
 * Unified Edge AI router for all 4 modalities.
 * - Text: pure JS TF-IDF JSON (always available: Expo Go, Web, APK)
 * - Image / Video / Audio: ONNX Runtime (available in EAS APK & Web; gracefully gated in Expo Go)
 */

import { analyzeAudioLocally, isAudioStudentBundled } from "./audioEngine";
import { analyzeImageLocally } from "./imageEngine";
import { isOnnxEdgeSupported } from "./ortRuntime";
import { analyzeTextLocally, getEdgeTextLimits } from "./textEngine";
import { analyzeVideoLocally } from "./videoEngine";

export { analyzeTextLocally, getEdgeTextLimits, isOnnxEdgeSupported };

export function getEdgeCapabilities() {
  const onnx = isOnnxEdgeSupported();
  return {
    text: true,
    image: onnx,
    video: onnx,
    audio: onnx && isAudioStudentBundled(),
    onnxRuntimeAvailable: onnx,
    audioStudentBundled: isAudioStudentBundled(),
  };
}

export async function analyzeMediaLocally(asset) {
  if (asset.mediaType === "image") return analyzeImageLocally(asset);
  if (asset.mediaType === "video") return analyzeVideoLocally(asset);
  if (asset.mediaType === "audio") return analyzeAudioLocally(asset);
  throw new Error(`Modalité Edge non supportée : ${asset.mediaType}`);
}
