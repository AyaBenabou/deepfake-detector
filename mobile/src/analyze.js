import { analyzeFile } from "./api";
import { analyzeLocally } from "./local";

/** Orchestrateur unique : exécute l'analyse soit en local (appareil), soit via l'API REST. */
export async function analyzeMedia({ mode, apiUrl, file }) {
  if (mode === "local") {
    return analyzeLocally(file);
  }
  return analyzeFile(apiUrl, file);
}
