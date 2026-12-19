/** Linear map from a data domain to a pixel range. */
export function linear([d0, d1], [r0, r1]) {
  const span = d1 - d0 || 1;
  return (value) => r0 + ((value - d0) / span) * (r1 - r0);
}

/** Round tick values covering [min, max] with a step of 1, 2 or 5 times a power of ten. */
export function ticks(min, max, target = 5) {
  if (!(max > min)) return [min];
  const raw = (max - min) / Math.max(1, target);
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((candidate) => candidate >= raw);
  const first = Math.ceil(min / step - 1e-9) * step;
  const out = [];
  for (let v = first; v <= max + step * 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

/** Pad a [min, max] extent outward to multiples of `step`. */
export function paddedExtent(values, step = 0.05, pad = 0.02) {
  const lo = Math.min(...values) - pad;
  const hi = Math.max(...values) + pad;
  return [Math.floor(lo / step + 1e-9) * step, Math.ceil(hi / step - 1e-9) * step].map((v) => Number(v.toFixed(10)));
}

/** Deterministic value in [0, 1) for jitter, so a re-render never moves a dot. */
export function hashUnit(index, salt = 0) {
  const x = Math.sin((index + 1) * 12.9898 + salt * 78.233) * 43758.5453;
  return x - Math.floor(x);
}
