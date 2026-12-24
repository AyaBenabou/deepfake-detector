/** Moteur d'inférence locale WEB (100 % navigateur via onnxruntime-web + WASM local). */
import { Asset } from "expo-asset";
import {
  IMG_SIZE,
  blendCamOnRgba,
  normalizeCam,
  rgbaToNchwFloat32,
} from "./preprocess";
import {
  buildLocalResult,
  explainImageLocal,
  fiabiliteFromDims,
  softmaxFake,
} from "./scoring";

const MODEL_ASSET = require("../../assets/models/mobile_detector_int8.onnx");

let ortPromise = null;
let sessionPromise = null;

/** Charge /ort/ort.wasm.min.js (copié dans public/ort/) sans dépendance réseau externe. */
function loadOrt() {
  if (!ortPromise) {
    ortPromise = new Promise((resolve, reject) => {
      if (window.ort) {
        window.ort.env.wasm.wasmPaths = "/ort/";
        window.ort.env.wasm.numThreads = 1;
        resolve(window.ort);
        return;
      }
      const script = document.createElement("script");
      script.src = "/ort/ort.wasm.min.js";
      script.onload = () => {
        if (!window.ort) {
          reject(new Error("ONNX Runtime Web introuvable après chargement."));
          return;
        }
        window.ort.env.wasm.wasmPaths = "/ort/";
        window.ort.env.wasm.numThreads = 1;
        resolve(window.ort);
      };
      script.onerror = () =>
        reject(new Error("Impossible de charger /ort/ort.wasm.min.js (lance npm install dans mobile/)."));
      document.head.appendChild(script);
    });
  }
  return ortPromise;
}

async function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await loadOrt();
      const asset = Asset.fromModule(MODEL_ASSET);
      await asset.downloadAsync();
      const session = await ort.InferenceSession.create(asset.uri, {
        executionProviders: ["wasm"],
      });
      return { ort, session };
    })();
  }
  return sessionPromise;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Impossible de lire l'image sélectionnée."));
    img.src = src;
  });
}

function renderHeatmapDataUrl(rgbaBlended) {
  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  const imgData = new ImageData(new Uint8ClampedArray(rgbaBlended), IMG_SIZE, IMG_SIZE);
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL("image/png");
}

export async function runImageModel(file) {
  const src = file.file ? URL.createObjectURL(file.file) : file.uri;
  try {
    const img = await loadImage(src);
    const fiabilite = fiabiliteFromDims(img.naturalWidth, img.naturalHeight);

    const canvas = document.createElement("canvas");
    canvas.width = IMG_SIZE;
    canvas.height = IMG_SIZE;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
    const rgba = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;

    const { ort, session } = await getSession();
    const input = new ort.Tensor("float32", rgbaToNchwFloat32(rgba), [1, 3, IMG_SIZE, IMG_SIZE]);
    const outputs = await session.run({ input });

    const score = softmaxFake(outputs.logits.data);
    let heatmap = null;
    if (outputs.cam?.data) {
      const camNorm = normalizeCam(outputs.cam.data);
      const blended = blendCamOnRgba(rgba, camNorm, 7, 0.45);
      heatmap = renderHeatmapDataUrl(blended);
    }

    return buildLocalResult({
      modalite: "image",
      score,
      fiabilite,
      heatmap,
      explication: explainImageLocal(score, fiabilite, Boolean(heatmap)),
    });
  } finally {
    if (file.file) URL.revokeObjectURL(src);
  }
}
