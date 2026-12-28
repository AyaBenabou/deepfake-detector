import { File, Paths } from "expo-file-system";

/** On-device persistence of the server address and the detection history. */

const FILE_NAME = "deepfake-detector.json";
export const MAX_HISTORY = 30;

export async function loadState() {
  try {
    const file = new File(Paths.document, FILE_NAME);
    if (!file.exists) return {};
    const state = JSON.parse(await file.text());
    return {
      apiUrl: typeof state.apiUrl === "string" ? state.apiUrl : undefined,
      history: Array.isArray(state.history) ? state.history : undefined,
    };
  } catch (err) {
    console.warn("Lecture de l'historique impossible :", err);
    return {};
  }
}

let pendingWrite = Promise.resolve();

/** Writes are queued so that two quick changes can never overlap in the file. */
export function saveState(state) {
  pendingWrite = pendingWrite
    .then(() => new File(Paths.document, FILE_NAME).write(JSON.stringify(state)))
    .catch((err) => console.warn("Enregistrement de l'historique impossible :", err));
  return pendingWrite;
}

export function createEntry(title, result) {
  const now = Date.now();
  return { id: `${now}-${Math.random().toString(36).slice(2, 8)}`, date: now, title, result };
}

/** Figures shown on the dashboard, computed only from saved analyses. */
export function computeStats(history) {
  const stats = { total: history.length, ai: 0, human: 0, uncertain: 0, text: 0, image: 0, audio: 0, video: 0 };
  for (const { result } of history) {
    if (result.label === "probablement généré") stats.ai += 1;
    else if (result.label === "probablement réel") stats.human += 1;
    else stats.uncertain += 1;
    if (result.media_type in stats) stats[result.media_type] += 1;
  }
  return stats;
}
