/**
 * Edge AI Video Detector (Option A): samples frames on-device and scores each frame
 * using Baptiste's quantized ONNX image student (`mobile_detector_int8.onnx`).
 */

import { Platform } from "react-native";

import { scoreImageRgbaLocally, scoreImageUriLocally } from "./imageEngine";
import { isOnnxEdgeSupported } from "./ortRuntime";

const MAX_FRAMES = 6;
const IMAGE_SIZE = 224;
const REAL_THRESHOLD = 0.35;
const FAKE_THRESHOLD = 0.65;

async function sampleVideoWeb(uri) {
  return new Promise((resolve, reject) => {
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.crossOrigin = "anonymous";
    video.preload = "auto";
    video.src = uri;

    video.onerror = () => reject(new Error("Impossible de décoder cette vidéo dans le navigateur."));
    video.onloadedmetadata = async () => {
      try {
        const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
        const count = Math.min(MAX_FRAMES, Math.max(2, Math.ceil(duration)));
        const times = Array.from({ length: count }, (_, i) =>
          count === 1 ? 0 : (duration * (i + 0.5)) / count
        );

        const canvas = document.createElement("canvas");
        canvas.width = IMAGE_SIZE;
        canvas.height = IMAGE_SIZE;
        const ctx = canvas.getContext("2d");

        const frames = [];
        for (const t of times) {
          await new Promise((resSeek) => {
            video.onseeked = () => resSeek();
            video.currentTime = Math.min(duration - 0.05, Math.max(0, t));
          });
          ctx.drawImage(video, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
          const rgba = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;
          const score = await scoreImageRgbaLocally(rgba);
          frames.push({ t: Math.round(t * 100) / 100, score: Math.round(score * 10000) / 10000 });
        }
        resolve({ frames, duration });
      } catch (err) {
        reject(err);
      }
    };
  });
}

async function sampleVideoNative(uri) {
  let VideoThumbnails;
  try {
    // eslint-disable-next-line global-require
    VideoThumbnails = require("expo-video-thumbnails");
  } catch {
    throw new Error(
      "Le module expo-video-thumbnails n'est pas présent dans ce build. Utilisez le mode Serveur ou compilez l'APK EAS."
    );
  }

  // Probe evenly spaced timestamps (0.5 s to 10 s); stop cleanly if past end of video.
  const candidateTimesMs = [500, 1500, 3000, 5000, 8000, 12000];
  const frames = [];
  for (const ms of candidateTimesMs) {
    try {
      const thumb = await VideoThumbnails.getThumbnailAsync(uri, { time: ms, quality: 0.9 });
      const score = await scoreImageUriLocally(thumb.uri);
      frames.push({ t: Math.round((ms / 1000) * 100) / 100, score: Math.round(score * 10000) / 10000 });
    } catch {
      if (frames.length > 0) break;
    }
  }
  if (!frames.length) {
    throw new Error("Aucune image n'a pu être extraite de cette vidéo en local.");
  }
  return { frames, duration: frames[frames.length - 1].t };
}

function scoreToLabel(score) {
  if (score >= FAKE_THRESHOLD) return "probablement généré";
  if (score <= REAL_THRESHOLD) return "probablement réel";
  return "incertain";
}

export async function analyzeVideoLocally(asset) {
  if (!isOnnxEdgeSupported()) {
    throw new Error(
      "L'analyse vidéo Edge ONNX nécessite l'APK compilé (EAS Build) ou la version Web. Utilisez le mode Serveur dans Expo Go."
    );
  }

  const startedAt = Date.now();
  const { frames, duration } =
    Platform.OS === "web" ? await sampleVideoWeb(asset.uri) : await sampleVideoNative(asset.uri);

  const meanScore = frames.reduce((acc, f) => acc + f.score, 0) / frames.length;
  const rounded = Math.round(meanScore * 10000) / 10000;
  const label = scoreToLabel(rounded);

  return {
    media_type: "video",
    execution: "local",
    score: rounded,
    label,
    thresholds: { human: REAL_THRESHOLD, ai: FAKE_THRESHOLD },
    frames,
    duration_seconds: Math.round(duration * 100) / 100,
    sampled_frames: frames.length,
    explication:
      `Analyse vidéo 100 % hors-ligne : ${frames.length} images extraites et évaluées par le modèle image INT8 (mobile_detector_int8.onnx). Passez en mode Serveur pour le détecteur GenD (CLIP ViT-L/14) avec recadrage facial YuNet.`,
    filename: asset.name || "video",
    elapsed_seconds: Math.round(((Date.now() - startedAt) / 1000) * 1000) / 1000,
    models: { "Vidéo Edge (frames + Détecteur image INT8)": rounded },
  };
}
