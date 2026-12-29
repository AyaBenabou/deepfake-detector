/**
 * Edge AI Image Detector using Baptiste's quantized ONNX model (`mobile_detector_int8.onnx`).
 *
 * Preprocessing matches `backend/services/image.py` (224x224 RGB, ImageNet mean/std,
 * NCHW float32, score = sigmoid(logit_fake - logit_real), bands 0.35 / 0.65).
 */

import { Platform } from "react-native";

import { getOrt, resolveBundledAssetUri } from "./ortRuntime";

const IMAGE_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const FAKE_IDX = 0;
const REAL_IDX = 1;
const REAL_THRESHOLD = 0.35;
const FAKE_THRESHOLD = 0.65;

let imageSessionPromise = null;

async function getImageSession() {
  const ort = getOrt();
  if (!ort) {
    throw new Error(
      "L'analyse Edge ONNX nécessite l'APK compilé (EAS Build) ou la version Web. Utilisez le mode Serveur dans Expo Go."
    );
  }
  if (!imageSessionPromise) {
    imageSessionPromise = (async () => {
      // eslint-disable-next-line global-require
      const modelUri = await resolveBundledAssetUri(require("../../assets/models/mobile_detector_int8.onnx"));
      const options = Platform.OS === "web" ? { executionProviders: ["wasm"] } : undefined;
      return ort.InferenceSession.create(modelUri, options);
    })().catch((err) => {
      imageSessionPromise = null;
      throw err;
    });
  }
  return imageSessionPromise;
}

function rgbaToNchwFloat32(rgba) {
  const plane = IMAGE_SIZE * IMAGE_SIZE;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i += 1) {
    const p = i * 4;
    out[i] = (rgba[p] / 255 - MEAN[0]) / STD[0];
    out[plane + i] = (rgba[p + 1] / 255 - MEAN[1]) / STD[1];
    out[2 * plane + i] = (rgba[p + 2] / 255 - MEAN[2]) / STD[2];
  }
  return out;
}

async function decodeImageToRgbaWeb(uri) {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = IMAGE_SIZE;
      canvas.height = IMAGE_SIZE;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
      resolve(ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data);
    };
    img.onerror = () => reject(new Error("Impossible de décoder cette image dans le navigateur."));
    img.src = uri;
  });
}

async function decodeImageToRgbaNative(uri) {
  // eslint-disable-next-line global-require
  const ImageManipulator = require("expo-image-manipulator");
  // eslint-disable-next-line global-require
  const jpeg = require("jpeg-js");
  // eslint-disable-next-line global-require
  const { Buffer } = require("buffer");

  const resized = await ImageManipulator.manipulateAsync(
    uri,
    [{ resize: { width: IMAGE_SIZE, height: IMAGE_SIZE } }],
    { compress: 0.95, format: ImageManipulator.SaveFormat.JPEG, base64: true }
  );
  const rawBytes = Buffer.from(resized.base64, "base64");
  const decoded = jpeg.decode(rawBytes, { useTArray: true });
  return decoded.data;
}

export async function scoreImageRgbaLocally(rgba) {
  const ort = getOrt();
  const session = await getImageSession();
  const nchw = rgbaToNchwFloat32(rgba);
  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor("float32", nchw, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
  const outputs = await session.run({ [inputName]: tensor });
  const logits = outputs[session.outputNames[0]].data;
  const margin = Number(logits[FAKE_IDX]) - Number(logits[REAL_IDX]);
  return 1 / (1 + Math.exp(-margin));
}

export async function scoreImageUriLocally(uri) {
  const rgba = Platform.OS === "web" ? await decodeImageToRgbaWeb(uri) : await decodeImageToRgbaNative(uri);
  return scoreImageRgbaLocally(rgba);
}

function scoreToLabel(score) {
  if (score >= FAKE_THRESHOLD) return "probablement généré";
  if (score <= REAL_THRESHOLD) return "probablement réel";
  return "incertain";
}

export async function analyzeImageLocally(asset) {
  const startedAt = Date.now();
  const score = await scoreImageUriLocally(asset.uri);
  const rounded = Math.round(score * 10000) / 10000;
  const label = scoreToLabel(rounded);

  return {
    media_type: "image",
    execution: "local",
    score: rounded,
    label,
    thresholds: { human: REAL_THRESHOLD, ai: FAKE_THRESHOLD },
    explication:
      "Analyse exécutée 100 % hors-ligne sur l'appareil avec le modèle quantifié INT8 (mobile_detector_int8.onnx). Passez en mode Serveur pour la carte d'occlusion détaillée.",
    filename: asset.name || "image",
    elapsed_seconds: Math.round(((Date.now() - startedAt) / 1000) * 1000) / 1000,
    models: { "Détecteur image INT8 (Edge)": rounded },
  };
}
