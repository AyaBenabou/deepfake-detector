/**
 * Exécuté automatiquement après `npm install` (local et EAS Build) :
 * 1. Copie le runtime WASM hors-ligne dans public/ort/ (pour la version Web).
 * 2. Patche onnxruntime-react-native/android/build.gradle :
 *    - Fige onnxruntime-android à la version installée (évite `latest.integration` sur Gradle 8.10).
 *    - Exclut `libreactnative.so` des libs packagées par ORT (doublon introduit avec React Native 0.76+).
 */
const fs = require("fs");
const path = require("path");

const root = path.resolve(__dirname, "..");

// 1. Fichiers WASM locaux pour le Web
const ortDist = path.join(root, "node_modules", "onnxruntime-web", "dist");
const publicOrt = path.join(root, "public", "ort");
if (fs.existsSync(ortDist)) {
  fs.mkdirSync(publicOrt, { recursive: true });
  for (const file of [
    "ort.wasm.min.js",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
  ]) {
    fs.copyFileSync(path.join(ortDist, file), path.join(publicOrt, file));
  }
}

// 2. Patchs Gradle pour onnxruntime-react-native (Gradle 8.10 + React Native 0.76)
const ortRnDir = path.join(root, "node_modules", "onnxruntime-react-native");
const ortPkgPath = path.join(ortRnDir, "package.json");
const ortGradlePath = path.join(ortRnDir, "android", "build.gradle");
if (fs.existsSync(ortPkgPath) && fs.existsSync(ortGradlePath)) {
  const { version } = JSON.parse(fs.readFileSync(ortPkgPath, "utf8"));
  const src = fs.readFileSync(ortGradlePath, "utf8");
  let patched = src.replace(
    /(com\.microsoft\.onnxruntime:onnxruntime-android(?:-qnn)?):latest\.integration@aar/g,
    `$1:${version}@aar`
  );
  if (!patched.includes("**/libreactnative.so")) {
    patched = patched.replace(
      '"**/libjsi.so",',
      '"**/libjsi.so",\n      "**/libreactnative.so",'
    );
  }
  if (patched !== src) {
    fs.writeFileSync(ortGradlePath, patched, "utf8");
    console.log(`[postinstall] onnxruntime-react-native patché (version ${version} + exclude libreactnative.so)`);
  }
}

// 3. Auto-détection de l'IP LAN pour le fallback APK standalone
const detectIpScript = path.join(__dirname, "detect-ip.js");
if (fs.existsSync(detectIpScript)) {
  require(detectIpScript);
}
