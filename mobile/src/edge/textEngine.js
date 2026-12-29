/**
 * 100% offline, pure-JavaScript Edge AI text detector (TF-IDF + Logistic Regression).
 *
 * Mathematically mirrors ``backend/services/text.py`` (sublinear_tf=True, L2 norm,
 * word 1-2 grams + char 3-5 grams) and decomposes exact linear log-odds contributions
 * down to every token and sentence. Works identically in Expo Go, Web, and APK builds.
 */

const SENTENCE_END = /[.!?…]+["'»)\]]*\s+/g;
const WORD_TOKEN = /[\p{L}\p{N}_]{2,}/gu;
const MAX_TERMS_PER_SIDE = 8;

let cachedModel = null;

function getModel() {
  if (!cachedModel) {
    // Metro bundles static JSON assets directly into the app (works offline in Expo Go & APK).
    cachedModel = require("../../assets/models/text_tfidf.json");
  }
  return cachedModel;
}

export function getEdgeTextLimits() {
  const model = getModel();
  return { min_words: model.min_words, max_chars: model.max_chars };
}

export function cleanText(raw) {
  if (raw == null) return "";
  let text = String(raw).normalize("NFKC");
  text = text.replace(/[\u200b-\u200f\u202a-\u202e\u2060\ufeff]/g, "");
  text = text.replace(/’/g, "'").replace(/‘/g, "'");
  text = text.replace(/“/g, '"').replace(/”/g, '"');
  text = text.replace(/https?:\/\/\S+|www\.\S+/gi, " URL ");
  text = text.replace(/\s+/g, " ");
  text = text.replace(/ +([.,;:!?])/g, "$1");
  return text.trim();
}

function lowerWithOffsets(text) {
  let lowered = "";
  const offsets = [];
  for (let i = 0; i < text.length; i += 1) {
    const lc = text[i].toLowerCase();
    lowered += lc;
    for (let k = 0; k < lc.length; k += 1) {
      offsets.push(i);
    }
  }
  return { lowered, offsets };
}

function extractWordNgrams(lowered, vocab) {
  const tokens = [];
  WORD_TOKEN.lastIndex = 0;
  let match;
  while ((match = WORD_TOKEN.exec(lowered)) !== null) {
    tokens.push({ text: match[0], start: match.index, end: match.index + match[0].length });
  }

  const occurrences = new Map();
  for (let size = 1; size <= 2; size += 1) {
    for (let i = 0; i <= tokens.length - size; i += 1) {
      const term = size === 1 ? tokens[i].text : `${tokens[i].text} ${tokens[i + 1].text}`;
      if (!Object.prototype.hasOwnProperty.call(vocab, term)) continue;
      const positions = [];
      for (let g = 0; g < size; g += 1) {
        for (let p = tokens[i + g].start; p < tokens[i + g].end; p += 1) {
          positions.push(p);
        }
      }
      let list = occurrences.get(term);
      if (!list) {
        list = [];
        occurrences.set(term, list);
      }
      list.push(positions);
    }
  }
  return occurrences;
}

function extractCharNgrams(lowered, vocab) {
  const occurrences = new Map();
  for (let size = 3; size <= 5; size += 1) {
    for (let start = 0; start <= lowered.length - size; start += 1) {
      const term = lowered.slice(start, start + size);
      if (!Object.prototype.hasOwnProperty.call(vocab, term)) continue;
      const positions = [];
      for (let k = 0; k < size; k += 1) {
        if (!/\s/.test(term[k])) positions.push(start + k);
      }
      let list = occurrences.get(term);
      if (!list) {
        list = [];
        occurrences.set(term, list);
      }
      list.push(positions);
    }
  }
  return occurrences;
}

function scoreFamily(occurrences, vocab, offsets, perChar, recordTerms) {
  // Compute unnormalized sublinear TF-IDF weights: (1 + ln(tf)) * idf
  const rawWeights = [];
  let sumSq = 0;
  for (const [term, places] of occurrences.entries()) {
    const [idf, coef] = vocab[term];
    const tf = places.length;
    const raw = (1 + Math.log(tf)) * idf;
    sumSq += raw * raw;
    rawWeights.push({ term, places, raw, coef });
  }
  const norm = Math.sqrt(sumSq);
  if (norm === 0) return { total: 0, terms: [] };

  let total = 0;
  const terms = [];
  for (const { term, places, raw, coef } of rawWeights) {
    const tfidf = raw / norm;
    const contribution = coef * tfidf;
    total += contribution;
    for (const chars of places) {
      if (!chars.length) continue;
      const share = contribution / places.length / chars.length;
      for (const pos of chars) {
        perChar[offsets[pos]] += share;
      }
    }
    if (recordTerms) {
      terms.push({ term, count: places.length, contribution });
    }
  }
  return { total, terms };
}

function splitSentences(text) {
  const spans = [];
  let start = 0;
  SENTENCE_END.lastIndex = 0;
  let match;
  while ((match = SENTENCE_END.exec(text)) !== null) {
    spans.push([start, match.index + match[0].length]);
    start = match.index + match[0].length;
  }
  if (start < text.length) spans.push([start, text.length]);
  return spans;
}

function round4(n) {
  return Math.round(n * 10000) / 10000;
}

function scoreToLabel(score, thresholds) {
  if (score >= thresholds.ai) return "probablement généré";
  if (score <= thresholds.human) return "probablement réel";
  return "incertain";
}

function buildSummary(label, topTerms) {
  const quote = (list) => list.slice(0, 3).map((item) => `«\u00a0${item.term}\u00a0»`).join(", ");
  const aiTerms = quote(topTerms.ai);
  const humanTerms = quote(topTerms.human);
  if (label === "probablement généré") {
    return (
      "Les formulations de ce texte ressemblent davantage aux textes d'IA vus à l'entraînement." +
      (aiTerms ? ` Termes ayant le plus pesé vers l'IA : ${aiTerms}.` : "")
    );
  }
  if (label === "probablement réel") {
    return (
      "Les formulations de ce texte ressemblent davantage aux textes humains vus à l'entraînement." +
      (humanTerms ? ` Termes ayant le plus pesé vers l'humain : ${humanTerms}.` : "")
    );
  }
  return (
    "Les indices se compensent : le modèle ne tranche pas." +
    (aiTerms ? ` Vers l'IA : ${aiTerms}.` : "") +
    (humanTerms ? ` Vers l'humain : ${humanTerms}.` : "")
  );
}

/** Analyze text 100% locally on the device and return the exact API JSON contract. */
export function analyzeTextLocally(rawText) {
  const startedAt = Date.now();
  const model = getModel();

  if (!rawText || !rawText.trim()) {
    throw new Error("Le texte est vide.");
  }
  if (rawText.length > model.max_chars) {
    throw new Error(`Texte trop long : ${model.max_chars} caractères maximum.`);
  }

  const text = cleanText(rawText);
  const wordCount = text ? text.split(" ").length : 0;
  if (wordCount < model.min_words) {
    throw new Error(`Texte trop court : ${model.min_words} mots minimum (${wordCount} reçus).`);
  }

  const { lowered, offsets } = lowerWithOffsets(text);
  const perChar = new Float64Array(text.length);

  const wordOcc = extractWordNgrams(lowered, model.word);
  const charOcc = extractCharNgrams(lowered, model.char);

  const wordRes = scoreFamily(wordOcc, model.word, offsets, perChar, true);
  const charRes = scoreFamily(charOcc, model.char, offsets, perChar, false);

  const logit = model.intercept + wordRes.total + charRes.total;
  const score = 1 / (1 + Math.exp(-logit));
  const label = scoreToLabel(score, model.thresholds);

  const tokens = [];
  const tokenRegex = /\S+/g;
  let m;
  while ((m = tokenRegex.exec(text)) !== null) {
    let sum = 0;
    for (let i = m.index; i < m.index + m[0].length; i += 1) sum += perChar[i];
    tokens.push({ text: m[0], start: m.index, contribution: round4(sum) });
  }

  const sentences = splitSentences(text).map(([s, e]) => {
    let sum = 0;
    for (let i = s; i < e; i += 1) sum += perChar[i];
    return { text: text.slice(s, e).trim(), start: s, contribution: round4(sum) };
  });

  wordRes.terms.sort((a, b) => a.contribution - b.contribution);
  const humanTerms = wordRes.terms
    .filter((t) => t.contribution < 0)
    .slice(0, MAX_TERMS_PER_SIDE)
    .map((t) => ({ ...t, contribution: round4(t.contribution) }));
  const aiTerms = wordRes.terms
    .filter((t) => t.contribution > 0)
    .reverse()
    .slice(0, MAX_TERMS_PER_SIDE)
    .map((t) => ({ ...t, contribution: round4(t.contribution) }));

  const aiPush = tokens.reduce((acc, t) => (t.contribution > 0 ? acc + t.contribution : acc), 0);
  const humanPush = tokens.reduce((acc, t) => (t.contribution < 0 ? acc + t.contribution : acc), 0);

  const explanation = {
    method: "linear_contributions",
    unit: "log-odds",
    intercept: round4(model.intercept),
    logit: round4(logit),
    ai_push: round4(aiPush),
    human_push: round4(humanPush),
    families: {
      words: round4(wordRes.total),
      characters: round4(charRes.total),
    },
    tokens,
    sentences,
    top_terms: { ai: aiTerms, human: humanTerms },
  };

  return {
    media_type: "text",
    execution: "local",
    score: round4(score),
    confidence: round4(Math.max(score, 1 - score)),
    label,
    thresholds: model.thresholds,
    explication: buildSummary(label, explanation.top_terms),
    explanation,
    word_count: wordCount,
    elapsed_seconds: Math.round(((Date.now() - startedAt) / 1000) * 1000) / 1000,
    models: { [model.model_name]: round4(score) },
  };
}
