export const colors = {
  canvas: "#F1F4F8",
  surface: "#FFFFFF",
  sunken: "#F5F7FA",
  line: "#DCE3EC",
  ink: "#17253A",
  inkSoft: "#46566C",
  inkMuted: "#66758B",
  onDark: "#FFFFFF",
  onDarkSoft: "#D5DFEA",
  accent: "#233A58",
  accentSoft: "#E8EEF5",
  ai: "#A94043",
  aiSoft: "#F8EDEE",
  human: "#2E765C",
  humanSoft: "#EAF3EE",
  uncertain: "#94651C",
  uncertainSoft: "#F6F0E3",
};

export const space = { xs: 4, sm: 8, md: 12, lg: 16, xl: 20, xxl: 28 };
export const radius = { sm: 8, md: 12, lg: 20 };

export const type = {
  display: { fontSize: 30, lineHeight: 37, fontWeight: "700", letterSpacing: -0.45, color: colors.ink },
  title: { fontSize: 22, lineHeight: 29, fontWeight: "700", color: colors.ink },
  heading: { fontSize: 17, lineHeight: 24, fontWeight: "600", color: colors.ink },
  body: { fontSize: 16, lineHeight: 24, color: colors.inkSoft },
  small: { fontSize: 14, lineHeight: 20, color: colors.inkMuted },
  figure: { fontSize: 14, fontWeight: "600", fontVariant: ["tabular-nums"], color: colors.ink },
};

export const shadow = {
  shadowColor: "#1D2B3E",
  shadowOpacity: 0.065,
  shadowRadius: 12,
  shadowOffset: { width: 0, height: 5 },
  elevation: 3,
};

/** Presentation of the labels / verdicts returned by both local and server engines. */
export function getVerdict(result) {
  const mediaType = result?.media_type || result?.modalite;
  const isText = mediaType === "text";
  const label = (result?.label || "").toLowerCase();
  const verdict = result?.verdict;
  if (verdict === "genere" || label === "probablement généré") {
    return {
      key: "ai",
      title: isText ? "Probablement écrit par une IA" : "Probablement généré par IA",
      short: "IA",
      color: colors.ai,
      soft: colors.aiSoft,
    };
  }
  if (verdict === "reel" || label === "probablement réel") {
    return {
      key: "human",
      title: isText ? "Probablement écrit par un humain" : "Probablement authentique",
      short: isText ? "Humain" : "Réel",
      color: colors.human,
      soft: colors.humanSoft,
    };
  }
  return {
    key: "uncertain",
    title: "Résultat incertain",
    short: "Incertain",
    color: colors.uncertain,
    soft: colors.uncertainSoft,
  };
}

export function formatPercent(value, digits = 0) {
  return `${(value * 100).toFixed(digits).replace(".", ",")} %`;
}

export function formatSigned(value) {
  const sign = value > 0 ? "+" : value < 0 ? "−" : "";
  return sign + Math.abs(value).toFixed(2).replace(".", ",");
}
