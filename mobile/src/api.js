import { Platform } from "react-native";

function cleanUrl(apiUrl) {
  return (apiUrl || "").trim().replace(/\/+$/, "");
}

async function parseError(res) {
  try {
    const body = await res.json();
    if (body?.detail) return String(body.detail);
  } catch {
    // Réponse non JSON
  }
  return `Erreur serveur (${res.status})`;
}

/** Vérifie que l'API stateless répond et renvoie l'état des modèles. */
export async function checkHealth(apiUrl) {
  const res = await fetch(`${cleanUrl(apiUrl)}/health`, {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

/** Envoie un média (image / vidéo / audio) à POST /analyze (stateless). */
export async function analyzeFile(apiUrl, file) {
  const form = new FormData();

  if (Platform.OS === "web") {
    const blob = file.file || (await (await fetch(file.uri)).blob());
    form.append("file", blob, file.name || "upload");
  } else {
    form.append("file", {
      uri: file.uri,
      name: file.name || "upload",
      type: file.mimeType || "application/octet-stream",
    });
  }

  const res = await fetch(`${cleanUrl(apiUrl)}/analyze`, {
    method: "POST",
    body: form,
    headers: { Accept: "application/json" },
  });

  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  return { ...data, execution: "serveur" };
}
