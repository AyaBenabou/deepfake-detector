/** Prétraitement ImageNet (224x224 NCHW) et génération de palette CAM. */

export const IMG_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/** Convertit un buffer RGBA (224x224x4) en tenseur NCHW Float32 normalisé ImageNet. */
export function rgbaToNchwFloat32(rgba) {
  const hw = IMG_SIZE * IMG_SIZE;
  const out = new Float32Array(3 * hw);

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    out[i] = (rgba[p] / 255 - MEAN[0]) / STD[0];
    out[hw + i] = (rgba[p + 1] / 255 - MEAN[1]) / STD[1];
    out[2 * hw + i] = (rgba[p + 2] / 255 - MEAN[2]) / STD[2];
  }
  return out;
}

/** Normalise la carte CAM (7x7) dans [0, 1]. */
export function normalizeCam(cam) {
  let maxVal = 0;
  for (let i = 0; i < cam.length; i++) {
    if (cam[i] > maxVal) maxVal = cam[i];
  }
  const out = new Float32Array(cam.length);
  if (maxVal <= 1e-8) return out;
  for (let i = 0; i < cam.length; i++) {
    out[i] = Math.max(0, cam[i]) / maxVal;
  }
  return out;
}

/** Palette Jet simplifiée : v in [0, 1] -> [R, G, B] dans [0, 255]. */
export function jetColor(v) {
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const r = clamp(1.5 - Math.abs(4 * v - 3));
  const g = clamp(1.5 - Math.abs(4 * v - 2));
  const b = clamp(1.5 - Math.abs(4 * v - 1));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/** Superpose une carte CAM (grid x grid) sur un buffer RGBA 224x224 (interpolation bilinéaire). */
export function blendCamOnRgba(rgba, camNorm, grid = 7, alpha = 0.45) {
  const out = new Uint8Array(rgba.length);
  const scale = (grid - 1) / (IMG_SIZE - 1);

  for (let y = 0; y < IMG_SIZE; y++) {
    const gy = y * scale;
    const y0 = Math.floor(gy);
    const y1 = Math.min(grid - 1, y0 + 1);
    const wy = gy - y0;

    for (let x = 0; x < IMG_SIZE; x++) {
      const gx = x * scale;
      const x0 = Math.floor(gx);
      const x1 = Math.min(grid - 1, x0 + 1);
      const wx = gx - x0;

      const v00 = camNorm[y0 * grid + x0];
      const v10 = camNorm[y0 * grid + x1];
      const v01 = camNorm[y1 * grid + x0];
      const v11 = camNorm[y1 * grid + x1];
      const v =
        (v00 * (1 - wx) + v10 * wx) * (1 - wy) +
        (v01 * (1 - wx) + v11 * wx) * wy;

      const [cr, cg, cb] = jetColor(v);
      const p = (y * IMG_SIZE + x) * 4;
      out[p] = Math.round(rgba[p] * (1 - alpha) + cr * alpha);
      out[p + 1] = Math.round(rgba[p + 1] * (1 - alpha) + cg * alpha);
      out[p + 2] = Math.round(rgba[p + 2] * (1 - alpha) + cb * alpha);
      out[p + 3] = 255;
    }
  }
  return out;
}
