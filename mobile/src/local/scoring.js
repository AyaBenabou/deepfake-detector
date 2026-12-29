/** Règles de scoring (3 bandes) et format JSON identique au backend FastAPI. */

export const SEUIL_REEL = 0.35;
export const SEUIL_GENERE = 0.65;

export function verdictFromScore(score) {
  if (score < SEUIL_REEL) return "reel";
  if (score < SEUIL_GENERE) return "incertain";
  return "genere";
}

export function labelFromScore(score) {
  const labels = {
    reel: "Probablement réel",
    incertain: "Incertain",
    genere: "Probablement généré",
  };
  return labels[verdictFromScore(score)];
}

export function fiabiliteFromDims(width, height) {
  const minDim = Math.min(width || 0, height || 0);
  if (minDim >= 224) return "elevee";
  if (minDim >= 128) return "moyenne";
  return "faible";
}

/** Softmax sur [logit_fake, logit_real] -> probabilité P(fake). */
export function softmaxFake(logits) {
  const a = logits[0];
  const b = logits[1];
  const m = Math.max(a, b);
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  return ea / (ea + eb);
}

export function explainImageLocal(score, fiabilite, hasHeatmap = false) {
  const verdict = verdictFromScore(score);
  const pct = Math.round(score * 100);
  let base;
  if (verdict === "genere") {
    base = `Indice élevé de génération artificielle (${pct} %).`;
  } else if (verdict === "reel") {
    base = `Peu d'indices de génération artificielle détectés (${pct} %).`;
  } else {
    base = `Résultat incertain (${pct} %) : vérifiez la source du média.`;
  }

  let note = hasHeatmap
    ? " Analyse exécutée en local sur cet appareil (modèle ONNX). La carte CAM surligne les zones influentes."
    : " Analyse exécutée en local sur cet appareil (modèle ONNX rapide). Passez en mode Serveur pour la carte de chaleur et l'analyse détaillée.";
  if (fiabilite === "faible") {
    note += " Attention : résolution faible, fiabilité réduite.";
  }
  return base + note + " Estimation probabiliste, pas une preuve absolue.";
}

export function buildLocalResult({
  modalite,
  score,
  explication,
  heatmap = null,
  segments = [],
  fiabilite = "moyenne",
  stub = false,
}) {
  const clamped = Math.max(0, Math.min(1, Number(score) || 0));
  const rounded = Math.round(clamped * 10000) / 10000;
  return {
    modalite,
    media_type: modalite,
    score: rounded,
    verdict: verdictFromScore(clamped),
    label: labelFromScore(clamped),
    thresholds: { human: SEUIL_REEL, ai: SEUIL_GENERE },
    fiabilite,
    heatmap,
    segments,
    segments_suspects: [],
    explication,
    stub,
    execution: "local",
    models: modalite === "image" && !stub ? { "Mobile-ONNX-INT8": rounded } : {},
  };
}
