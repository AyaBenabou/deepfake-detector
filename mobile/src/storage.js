import { Platform } from "react-native";

/** On-device persistence of the server address, execution mode and detection history (Expo 52). */

const FILE_NAME = "synthscan-state.json";
export const MAX_HISTORY = 30;

export async function loadState() {
  try {
    let serialized;
    if (Platform.OS === "web") {
      if (typeof window === "undefined") return {};
      serialized = window.localStorage.getItem(FILE_NAME);
      if (!serialized) return {};
    } else {
      const FileSystem = await import("expo-file-system");
      if (!FileSystem.documentDirectory) return {};
      const fileUri = `${FileSystem.documentDirectory}${FILE_NAME}`;
      const info = await FileSystem.getInfoAsync(fileUri);
      if (!info.exists) return {};
      serialized = await FileSystem.readAsStringAsync(fileUri);
    }
    const state = JSON.parse(serialized);
    return {
      apiUrl: typeof state.apiUrl === "string" ? state.apiUrl : undefined,
      mode: state.mode === "local" || state.mode === "server" ? state.mode : undefined,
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
    .then(async () => {
      const serialized = JSON.stringify(state);
      if (Platform.OS === "web") {
        if (typeof window !== "undefined") window.localStorage.setItem(FILE_NAME, serialized);
        return;
      }
      const FileSystem = await import("expo-file-system");
      if (!FileSystem.documentDirectory) return;
      const fileUri = `${FileSystem.documentDirectory}${FILE_NAME}`;
      await FileSystem.writeAsStringAsync(fileUri, serialized);
    })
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
    const label = (result?.label || "").toLowerCase();
    const verdict = result?.verdict;
    if (verdict === "genere" || label === "probablement généré") stats.ai += 1;
    else if (verdict === "reel" || label === "probablement réel") stats.human += 1;
    else stats.uncertain += 1;
    const mediaType = result?.media_type || result?.modalite;
    if (mediaType in stats) stats[mediaType] += 1;
  }
  return stats;
}
