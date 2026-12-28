import { Platform } from "react-native";

export const colors = {
  canvas: "#F4F5F2",
  surface: "#FFFFFF",
  sunken: "#ECEEE9",
  line: "#DEE1DA",
  ink: "#10211F",
  inkSoft: "#46544F",
  inkMuted: "#65716C",
  onDark: "#F5F8F4",
  onDarkSoft: "#B4C8C1",
  accent: "#0E5A4E",
  accentSoft: "#DDEBE5",
  ai: "#B93B22",
  aiSoft: "#FBE7E1",
  human: "#1D6A8C",
  humanSoft: "#DFEDF4",
  uncertain: "#8A6100",
  uncertainSoft: "#F8ECCF",
};

export const gradients = {
  hero: "linear-gradient(150deg, #0C2B29 0%, #11423B 60%, #1B5C4F 100%)",
  button: "linear-gradient(180deg, #14695B 0%, #0C5044 100%)",
};

export const space = { xs: 4, sm: 8, md: 12, lg: 16, xl: 20, xxl: 28 };
export const radius = { sm: 8, md: 14, lg: 20 };

const serif = Platform.select({ ios: "Georgia", android: "serif", default: "Georgia, serif" });

export const type = {
  display: { fontFamily: serif, fontSize: 30, lineHeight: 37, color: colors.ink },
  title: { fontFamily: serif, fontSize: 22, lineHeight: 28, color: colors.ink },
  heading: { fontSize: 16, lineHeight: 22, fontWeight: "700", color: colors.ink },
  body: { fontSize: 15, lineHeight: 22, color: colors.inkSoft },
  small: { fontSize: 13, lineHeight: 18, color: colors.inkMuted },
  figure: { fontSize: 13, fontWeight: "600", fontVariant: ["tabular-nums"], color: colors.ink },
};

export const shadow = { boxShadow: "0px 6px 20px rgba(16, 33, 31, 0.07)" };

/** Presentation of the labels returned by the API. */
export function getVerdict(result) {
  const isText = result.media_type === "text";
  if (result.label === "probablement généré") {
    return {
      key: "ai",
      title: isText ? "Probablement écrit par une IA" : "Probablement généré par IA",
      short: "IA",
      color: colors.ai,
      soft: colors.aiSoft,
    };
  }
  if (result.label === "probablement réel") {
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
