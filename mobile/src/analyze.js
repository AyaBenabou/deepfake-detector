import { analyzeMedia as analyzeMediaApi } from "./api";
import { analyzeLocally } from "./local";

/**
 * Orchestrateur unique : exécute l'analyse soit en local (appareil, ONNX pour les images),
 * soit via l'API REST FastAPI.
 */
export async function analyzeMediaLocalOrServer({ mode, apiUrl, file }) {
  if (mode === "local" && (file?.mediaType === "image" || (file?.mimeType || "").startsWith("image/"))) {
    return analyzeLocally(file);
  }
  if (mode === "local") {
    return analyzeLocally(file);
  }
  return analyzeMediaApi(apiUrl, file);
}

export { analyzeMediaLocalOrServer as analyzeMedia };
