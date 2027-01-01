/**
 * Zero-violet scientific colormaps and RGB/RGBA LUT helpers for CosmoSight.
 * Every color stays strictly outside violet/purple hues.
 */

export type RgbTuple = [number, number, number];
export type RgbaTuple = [number, number, number, number];

export const MORPHOLOGY_PALETTE: readonly string[] = [
  "#FB7185", // 0 Disturbed
  "#F97316", // 1 Merging
  "#FBBF24", // 2 Round Smooth
  "#FDE047", // 3 In-Between Round Smooth
  "#A3E635", // 4 Cigar-Shaped Smooth
  "#34D399", // 5 Barred Spiral
  "#2DD4BF", // 6 Unbarred Tight Spiral
  "#22D3EE", // 7 Unbarred Loose Spiral
  "#5AB9FC", // 8 Edge-On Without Bulge
  "#3B82F6", // 9 Edge-On With Bulge
] as const;

export const GZ10_CLASS_LABELS: readonly string[] = [
  "Disturbed",
  "Merging",
  "Round Smooth",
  "In-Between Round Smooth",
  "Cigar-Shaped Smooth",
  "Barred Spiral",
  "Unbarred Tight Spiral",
  "Unbarred Loose Spiral",
  "Edge-On Without Bulge",
  "Edge-On With Bulge",
] as const;

export const LC_CLASS_LABELS: readonly string[] = [
  "Confirmed Exoplanet",
  "Eclipsing Binary",
  "Non-Transit / Astrophysical FP",
] as const;

export const REDSHIFT_STOPS: readonly string[] = [
  "#3B82F6",
  "#22D3EE",
  "#FBBF24",
  "#FB7185",
] as const;

export const ANOMALY_STOPS: readonly string[] = [
  "#334155",
  "#FBBF24",
  "#FB7185",
] as const;

export const CAM_STOPS: readonly string[] = [
  "#0B1220",
  "#1D4ED8",
  "#22D3EE",
  "#FBBF24",
  "#FB7185",
] as const;

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

export function hexToRgb(hex: string): RgbTuple {
  const clean = hex.trim().replace(/^#/, "");
  const expanded =
    clean.length === 3
      ? `${clean[0]}${clean[0]}${clean[1]}${clean[1]}${clean[2]}${clean[2]}`
      : clean;
  if (!/^[0-9a-fA-F]{6}$/.test(expanded)) {
    return [90, 185, 252];
  }
  const n = Number.parseInt(expanded, 16);
  return [(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff];
}

export function rgbToHex([r, g, b]: RgbTuple): string {
  const toHex = (c: number) =>
    Math.max(0, Math.min(255, Math.round(c)))
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export function rgbToCss([r, g, b]: RgbTuple, alpha = 1): string {
  const rr = Math.max(0, Math.min(255, Math.round(r)));
  const gg = Math.max(0, Math.min(255, Math.round(g)));
  const bb = Math.max(0, Math.min(255, Math.round(b)));
  if (alpha >= 1) return `rgb(${rr}, ${gg}, ${bb})`;
  return `rgba(${rr}, ${gg}, ${bb}, ${clamp01(alpha)})`;
}

export function lerpRgb(a: RgbTuple, b: RgbTuple, t: number): RgbTuple {
  const k = clamp01(t);
  return [
    Math.round(a[0] + (b[0] - a[0]) * k),
    Math.round(a[1] + (b[1] - a[1]) * k),
    Math.round(a[2] + (b[2] - a[2]) * k),
  ];
}

const REDSHIFT_STOP_RGB: readonly RgbTuple[] = REDSHIFT_STOPS.map(hexToRgb);
const ANOMALY_STOP_RGB: readonly RgbTuple[] = ANOMALY_STOPS.map(hexToRgb);
const CAM_STOP_RGB: readonly RgbTuple[] = CAM_STOPS.map(hexToRgb);
const MORPHOLOGY_RGB_LIST: readonly RgbTuple[] = MORPHOLOGY_PALETTE.map(hexToRgb);

export function sampleStopsRgb(stops: readonly RgbTuple[], t: number): RgbTuple {
  const u = clamp01(t);
  const count = stops.length;
  if (count === 0) return [90, 185, 252];
  if (count === 1) return stops[0];
  const scaled = u * (count - 1);
  const idx = Math.min(count - 2, Math.floor(scaled));
  return lerpRgb(stops[idx], stops[idx + 1], scaled - idx);
}

export function sampleStopsHex(stops: readonly RgbTuple[], t: number): string {
  return rgbToHex(sampleStopsRgb(stops, t));
}

export function getMorphologyColor(classId: number): string {
  const idx = Number.isFinite(classId)
    ? Math.max(0, Math.min(MORPHOLOGY_PALETTE.length - 1, Math.round(classId)))
    : 0;
  return MORPHOLOGY_PALETTE[idx];
}

export function getMorphologyRgb(classId: number): RgbTuple {
  const idx = Number.isFinite(classId)
    ? Math.max(0, Math.min(MORPHOLOGY_RGB_LIST.length - 1, Math.round(classId)))
    : 0;
  return MORPHOLOGY_RGB_LIST[idx];
}

export function sampleRedshiftRgb(z: number, zMin = 0, zMax = 0.45): RgbTuple {
  const span = zMax - zMin;
  const t = span > 0 ? (z - zMin) / span : 0;
  return sampleStopsRgb(REDSHIFT_STOP_RGB, t);
}

export function sampleRedshiftColor(z: number, zMin = 0, zMax = 0.45): string {
  return rgbToHex(sampleRedshiftRgb(z, zMin, zMax));
}

export function sampleAnomalyRgb(score: number, min = 0, max = 1): RgbTuple {
  const span = max - min;
  const t = span > 0 ? (score - min) / span : 0;
  return sampleStopsRgb(ANOMALY_STOP_RGB, t);
}

export function sampleAnomalyColor(score: number, min = 0, max = 1): string {
  return rgbToHex(sampleAnomalyRgb(score, min, max));
}

/**
 * Build a 256-entry RGBA lookup table for forward-only ConvNeXt CAM or ViT attention overlays.
 */
export function buildCamRgbaLut(
  stops: readonly string[] = CAM_STOPS,
  maxAlpha = 215,
): Uint8ClampedArray {
  const rgbStops = stops.map(hexToRgb);
  const lut = new Uint8ClampedArray(256 * 4);
  const alphaCap = Math.max(0, Math.min(255, Math.round(maxAlpha)));
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    const [r, g, b] = sampleStopsRgb(rgbStops, t);
    const alpha = t < 0.06 ? 0 : Math.round(Math.pow((t - 0.06) / 0.94, 0.85) * alphaCap);
    const off = i * 4;
    lut[off] = r;
    lut[off + 1] = g;
    lut[off + 2] = b;
    lut[off + 3] = alpha;
  }
  return lut;
}

export const CAM_RGBA_LUT: Uint8ClampedArray = buildCamRgbaLut(CAM_STOPS, 215);

export function sampleCamRgba(value: number, maxAlpha = 0.85): RgbaTuple {
  const t = clamp01(value);
  const [r, g, b] = sampleStopsRgb(CAM_STOP_RGB, t);
  const a =
    t < 0.06
      ? 0
      : Math.round(Math.pow((t - 0.06) / 0.94, 0.85) * clamp01(maxAlpha) * 255);
  return [r, g, b, a];
}

/**
 * Bilinearly sample a normalized 2D heatmap grid into an RGBA Uint8ClampedArray buffer
 * suitable for canvas putImageData().
 */
export function renderHeatmapGridToRgba(
  grid: number[][],
  outWidth: number,
  outHeight: number,
  lut: Uint8ClampedArray = CAM_RGBA_LUT,
): Uint8ClampedArray {
  const rows = grid.length;
  const cols = rows > 0 ? grid[0].length : 0;
  const pixels = new Uint8ClampedArray(outWidth * outHeight * 4);
  if (rows === 0 || cols === 0 || outWidth <= 0 || outHeight <= 0) {
    return pixels;
  }

  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let r = 0; r < rows; r++) {
    const row = grid[r];
    for (let c = 0; c < cols; c++) {
      const v = row[c];
      if (!Number.isFinite(v)) continue;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }
  const span = maxVal > minVal ? maxVal - minVal : 1;

  for (let y = 0; y < outHeight; y++) {
    const gy = rows > 1 ? (y / (outHeight - 1)) * (rows - 1) : 0;
    const y0 = Math.floor(gy);
    const y1 = Math.min(rows - 1, y0 + 1);
    const wy = gy - y0;

    for (let x = 0; x < outWidth; x++) {
      const gx = cols > 1 ? (x / (outWidth - 1)) * (cols - 1) : 0;
      const x0 = Math.floor(gx);
      const x1 = Math.min(cols - 1, x0 + 1);
      const wx = gx - x0;

      const v00 = grid[y0][x0] ?? 0;
      const v10 = grid[y0][x1] ?? v00;
      const v01 = grid[y1][x0] ?? v00;
      const v11 = grid[y1][x1] ?? v01;
      const v0 = v00 + (v10 - v00) * wx;
      const v1 = v01 + (v11 - v01) * wx;
      const raw = v0 + (v1 - v0) * wy;

      const norm = maxVal > minVal ? clamp01((raw - minVal) / span) : 0;
      const lutIdx = Math.min(255, Math.max(0, Math.round(norm * 255))) * 4;
      const dst = (y * outWidth + x) * 4;
      pixels[dst] = lut[lutIdx];
      pixels[dst + 1] = lut[lutIdx + 1];
      pixels[dst + 2] = lut[lutIdx + 2];
      pixels[dst + 3] = lut[lutIdx + 3];
    }
  }
  return pixels;
}
