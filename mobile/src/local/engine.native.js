/** Moteur d'inférence locale NATIF Android/iOS (onnxruntime-react-native). */
import "./polyfill.native";
import { Asset } from "expo-asset";
import * as ImageManipulator from "expo-image-manipulator";
import { Buffer } from "buffer";
import jpeg from "jpeg-js";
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

let ortModule = null;
let sessionPromise = null;

function getOrtNative() {
  if (!ortModule) {
    try {
      const mod = require("onnxruntime-react-native");
      if (!mod?.InferenceSession) throw new Error("module natif absent");
      ortModule = mod;
    } catch {
      throw new Error(
        "L'inférence ONNX sur téléphone nécessite un build natif (npx expo run:android) et n'est pas disponible dans Expo Go. Utilise la version Web (npm run web) ou le mode Serveur."
      );
    }
  }
  return ortModule;
}

async function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = getOrtNative();
      const asset = Asset.fromModule(MODEL_ASSET);
      await asset.downloadAsync();
      const modelPath = asset.localUri || asset.uri;
      return ort.InferenceSession.create(modelPath);
    })().catch((e) => {
      sessionPromise = null;
      throw e;
    });
  }
  return sessionPromise;
}

export async function runImageModel(file) {
  const ort = getOrtNative();

  // Mesure des dimensions d'origine puis redimensionnement 224x224
  const orig = await ImageManipulator.manipulateAsync(file.uri, [], {
    format: ImageManipulator.SaveFormat.JPEG,
  });
  const fiabilite = fiabiliteFromDims(orig.width, orig.height);

  const resized = await ImageManipulator.manipulateAsync(
    file.uri,
    [{ resize: { width: IMG_SIZE, height: IMG_SIZE } }],
    { format: ImageManipulator.SaveFormat.JPEG, compress: 0.95, base64: true }
  );

  const decoded = jpeg.decode(Buffer.from(resized.base64, "base64"), { useTArray: true });
  const rgba = decoded.data;

  const session = await getSession();
  const input = new ort.Tensor("float32", rgbaToNchwFloat32(rgba), [1, 3, IMG_SIZE, IMG_SIZE]);
  const outputs = await session.run({ input });

  const score = softmaxFake(outputs.logits.data);
  let heatmap = null;
  if (outputs.cam?.data) {
    const camNorm = normalizeCam(outputs.cam.data);
    const blended = blendCamOnRgba(rgba, camNorm, 7, 0.45);
    const encoded = jpeg.encode({ data: blended, width: IMG_SIZE, height: IMG_SIZE }, 90);
    heatmap = `data:image/jpeg;base64,${Buffer.from(encoded.data).toString("base64")}`;
  }

  return buildLocalResult({
    modalite: "image",
    score,
    fiabilite,
    heatmap,
    explication: explainImageLocal(score, fiabilite, Boolean(heatmap)),
  });
}
