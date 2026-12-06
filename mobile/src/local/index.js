/** Point d'entrée unique de l'inférence locale (embarquée sur l'appareil). */
import { runImageModel } from "./engine";
import { buildLocalResult } from "./scoring";

const EXT = {
  image: ["jpg", "jpeg", "png", "webp", "bmp", "heic"],
  video: ["mp4", "mov", "avi", "mkv", "webm", "3gp"],
  audio: ["mp3", "wav", "m4a", "opus", "ogg", "amr", "aac", "flac"],
};

function detectModality(file) {
  const mime = (file?.mimeType || "").split("/")[0];
  if (mime === "image" || mime === "video" || mime === "audio") return mime;
  const ext = (file?.name || "").split(".").pop()?.toLowerCase();
  for (const [mod, list] of Object.entries(EXT)) {
    if (list.includes(ext)) return mod;
  }
  throw new Error("Type de fichier non supporté.");
}

export async function analyzeLocally(file) {
  const modality = detectModality(file);

  if (modality === "image") {
    return runImageModel(file);
  }

  return buildLocalResult({
    modalite: modality,
    score: 0.5,
    fiabilite: "faible",
    heatmap: null,
    segments: [],
    explication: `Modèle local ${modality} non encore embarqué (stub).`,
    stub: true,
  });
}
