import { Platform } from "react-native";

// Mode par défaut : "local" (inférence embarquée ONNX sur l'appareil, sans serveur).
export const DEFAULT_MODE = "local";

// URL utilisée uniquement quand l'utilisateur bascule en mode "Serveur (API)".
export const DEFAULT_API_URL =
  Platform.OS === "web" ? "http://localhost:8000" : "http://192.168.1.XX:8000";
