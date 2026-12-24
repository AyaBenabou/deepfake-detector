/**
 * Test automatisé du pipeline local (simulation stricte d'environnement Hermes sans Buffer/window/process
 * + inférence réelle sur assets/models/mobile_detector_int8.onnx + vérification des modules natifs).
 */
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const ort = require("onnxruntime-web");

const ROOT = path.resolve(__dirname, "..");

// 1. Vérifier que tous les modules natifs requis par engine.native.js sont bien installés
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, "package.json"), "utf8"));
const REQUIRED_NATIVE = [
  "expo-asset",
  "expo-file-system",
  "expo-document-picker",
  "expo-image-manipulator",
  "onnxruntime-react-native",
  "jpeg-js",
  "buffer",
];
for (const dep of REQUIRED_NATIVE) {
  assert(pkg.dependencies[dep], `Dépendance manquante dans package.json : ${dep}`);
  assert(
    fs.existsSync(path.join(ROOT, "node_modules", dep)),
    `Module absent de node_modules : ${dep}`
  );
}
console.log("[1/4] Modules natifs et dépendances vérifiés.");

// 2. Générer une vraie image JPEG 224x224 en base64 (comme expo-image-manipulator)
const jpegHost = require("jpeg-js");
const rawRgba = new Uint8Array(224 * 224 * 4);
for (let i = 0; i < 224 * 224; i++) {
  rawRgba[i * 4] = (i % 224);
  rawRgba[i * 4 + 1] = 140;
  rawRgba[i * 4 + 2] = 120;
  rawRgba[i * 4 + 3] = 255;
}
const sampleJpegBase64 = jpegHost
  .encode({ data: rawRgba, width: 224, height: 224 }, 90)
  .data.toString("base64");

// 3. Exécuter jpeg-js + polyfill Buffer dans un contexte VM Hermes (ZÉRO Buffer/process/window/document global)
function runInHermesVm(code, extraGlobals = {}) {
  const sandbox = {
    console,
    Uint8Array,
    Int32Array,
    Uint16Array,
    Float32Array,
    ArrayBuffer,
    DataView,
    Math,
    Error,
    TypeError,
    RangeError,
    ...extraGlobals,
  };
  sandbox.globalThis = sandbox;
  sandbox.global = sandbox;
  const ctx = vm.createContext(sandbox);

  // Mini require() qui exécute les modules CJS DANS le contexte Hermes (sans Buffer global Node)
  const cache = new Map();
  const hermesRequire = (id, fromDir = ROOT) => {
    const lookup = id === "buffer" ? "buffer/" : id;
    const resolved = require.resolve(lookup, { paths: [fromDir] });
    if (cache.has(resolved)) return cache.get(resolved).exports;
    const mod = { exports: {} };
    cache.set(resolved, mod);
    const src = fs.readFileSync(resolved, "utf8");
    const fn = vm.runInContext(
      `(function(exports, require, module, __filename, __dirname) {\n${src}\n})`,
      ctx,
      { filename: resolved }
    );
    fn(mod.exports, (child) => hermesRequire(child, path.dirname(resolved)), mod, resolved, path.dirname(resolved));
    return mod.exports;
  };

  return vm.runInContext(`(function(require) {\n${code}\n})`, ctx)(hermesRequire);
}

// Vérifie que sans polyfill, jpeg.encode échoue bien dans Hermes (preuve que la sandbox est fidèle)
assert.throws(
  () =>
    runInHermesVm(
      `const jpeg = require("jpeg-js");
       jpeg.encode({ data: new Uint8Array(4 * 4 * 4), width: 4, height: 4 }, 90);`
    ),
  /Buffer/i,
  "La sandbox Hermes doit détecter l'absence de Buffer global"
);

// Vérifie qu'avec notre polyfill Buffer, decode + encode fonctionnent dans Hermes sans aucun global Node
const { decodedRgba, reencodedBase64 } = runInHermesVm(
  `const { Buffer } = require("buffer");
   if (typeof globalThis.Buffer === "undefined") globalThis.Buffer = Buffer;
   const jpeg = require("jpeg-js");
   const decoded = jpeg.decode(Buffer.from(SAMPLE_B64, "base64"), { useTArray: true });
   const encoded = jpeg.encode({ data: decoded.data, width: 224, height: 224 }, 90);
   return {
     decodedRgba: decoded.data,
     reencodedBase64: Buffer.from(encoded.data).toString("base64"),
   };`,
  { SAMPLE_B64: sampleJpegBase64 }
);
assert.strictEqual(decodedRgba.length, 224 * 224 * 4);
assert(reencodedBase64.length > 500, "JPEG réencodé vide");
console.log("[2/4] Simulation stricte Hermes (sans Buffer/process/window) OK.");

// 4. Exécuter le vrai modèle mobile_detector_int8.onnx + preprocess.js + scoring.js + blendCamOnRgba + jpeg.encode
(async () => {
  const { IMG_SIZE, rgbaToNchwFloat32, normalizeCam, blendCamOnRgba } = await import(
    "file://" + path.join(ROOT, "src", "local", "preprocess.js").replace(/\\/g, "/")
  );
  const { softmaxFake, fiabiliteFromDims, buildLocalResult, explainImageLocal } = await import(
    "file://" + path.join(ROOT, "src", "local", "scoring.js").replace(/\\/g, "/")
  );

  const modelPath = path.join(ROOT, "assets", "models", "mobile_detector_int8.onnx");
  assert(fs.existsSync(modelPath), "Modèle ONNX introuvable");
  const session = await ort.InferenceSession.create(fs.readFileSync(modelPath), {
    executionProviders: ["wasm"],
  });

  const input = new ort.Tensor("float32", rgbaToNchwFloat32(decodedRgba), [1, 3, IMG_SIZE, IMG_SIZE]);
  const t0 = Date.now();
  const outputs = await session.run({ input });
  const inferMs = Date.now() - t0;

  const score = softmaxFake(outputs.logits.data);
  const fiabilite = fiabiliteFromDims(224, 224);

  let heatmapDataUri = null;
  if (outputs.cam?.data) {
    const camNorm = normalizeCam(outputs.cam.data);
    const blended = blendCamOnRgba(decodedRgba, camNorm, 7, 0.45);
    // Encodage final de la heatmap dans la sandbox Hermes (comme engine.native.js)
    heatmapDataUri = runInHermesVm(
      `const { Buffer } = require("buffer");
       if (typeof globalThis.Buffer === "undefined") globalThis.Buffer = Buffer;
       const jpeg = require("jpeg-js");
       const encoded = jpeg.encode({ data: BLENDED, width: 224, height: 224 }, 90);
       return "data:image/jpeg;base64," + Buffer.from(encoded.data).toString("base64");`,
      { BLENDED: blended }
    );
  }

  const result = buildLocalResult({
    modalite: "image",
    score,
    fiabilite,
    heatmap: heatmapDataUri,
    explication: explainImageLocal(score, fiabilite, Boolean(heatmapDataUri)),
  });

  assert.strictEqual(result.modalite, "image");
  assert.strictEqual(result.execution, "local");
  assert(result.score >= 0 && result.score <= 1);

  if (heatmapDataUri) {
    assert(result.heatmap.startsWith("data:image/jpeg;base64,"));
    // Vérifier que la heatmap produite est bien un JPEG 224x224 décodable
    const check = jpegHost.decode(Buffer.from(result.heatmap.split(",")[1], "base64"));
    assert.strictEqual(check.width, 224);
    assert.strictEqual(check.height, 224);
    console.log(`[3/4] Inférence ONNX + heatmap JPEG 224x224 OK (score=${result.score}, verdict=${result.verdict}, ${inferMs} ms).`);
  } else {
    assert.strictEqual(result.heatmap, null);
    console.log(`[3/4] Inférence ONNX (sans CAM) OK (score=${result.score}, verdict=${result.verdict}, ${inferMs} ms).`);
  }

  // Vérifier que engine.native.js importe bien polyfill.native en premier
  const nativeSrc = fs.readFileSync(path.join(ROOT, "src", "local", "engine.native.js"), "utf8");
  const idxPoly = nativeSrc.indexOf('import "./polyfill.native"');
  const idxJpeg = nativeSrc.indexOf('import jpeg from "jpeg-js"');
  assert(idxPoly !== -1 && idxPoly < idxJpeg, "polyfill.native doit être importé avant jpeg-js");
  console.log("[4/4] Ordre d'import engine.native.js vérifié.");
  console.log("ALL_LOCAL_TESTS_PASSED");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
