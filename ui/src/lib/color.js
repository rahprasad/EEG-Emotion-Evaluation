// Diverging colour scale for scalp maps: blue, neutral grey, red.
// Interpolated in OKLab so equal steps in value look like equal steps in colour.

const STOPS = { neg: "#1757ac", mid: "#efefef", pos: "#c8322f" };
const LUT_SIZE = 257;

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSrgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

function rgbToOklab([r, g, b]) {
  const [lr, lg, lb] = [r, g, b].map((v) => toLinear(v / 255));
  const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
  const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
  const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function oklabToRgb([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ].map((v) => Math.round(255 * Math.min(1, Math.max(0, toSrgb(v)))));
}

function buildLut() {
  const [neg, mid, pos] = [STOPS.neg, STOPS.mid, STOPS.pos].map((hex) => rgbToOklab(hexToRgb(hex)));
  const lut = new Uint8ClampedArray(LUT_SIZE * 3);
  for (let i = 0; i < LUT_SIZE; i += 1) {
    const t = (i / (LUT_SIZE - 1)) * 2 - 1;
    const [from, to, k] = t < 0 ? [mid, neg, -t] : [mid, pos, t];
    const rgb = oklabToRgb(from.map((v, j) => v + (to[j] - v) * k));
    lut.set(rgb, i * 3);
  }
  return lut;
}

const LUT = buildLut();

/** Index into the lookup table for t in [-1, 1]; values outside are clamped. */
export function divergingIndex(t) {
  const clamped = Number.isFinite(t) ? Math.min(1, Math.max(-1, t)) : 0;
  return Math.round(((clamped + 1) / 2) * (LUT_SIZE - 1)) * 3;
}

export function divergingRgb(t) {
  const i = divergingIndex(t);
  return [LUT[i], LUT[i + 1], LUT[i + 2]];
}

export function divergingCss(t) {
  const [r, g, b] = divergingRgb(t);
  return `rgb(${r} ${g} ${b})`;
}

export { LUT as DIVERGING_LUT };
