// Scalp-map maths, no DOM. Electrode positions are in head units: the head is
// the unit circle, x to the right ear, y to the nose.

/**
 * Precompute, for every cell of a size x size grid over [-1, 1]^2, the
 * normalised Gaussian weight of each electrode. A frame is then one weighted
 * average per cell. This is smoothing, not measurement: between electrodes the
 * colour is a blend of what the nearby electrodes recorded.
 */
export function kernelWeights(channels, size = 96, sigma = 0.17) {
  const n = channels.length;
  const weights = new Float32Array(size * size * n);
  const inside = new Uint8Array(size * size);
  const twoSigmaSq = 2 * sigma * sigma;
  for (let row = 0; row < size; row += 1) {
    const y = 1 - ((row + 0.5) * 2) / size;
    for (let col = 0; col < size; col += 1) {
      const x = -1 + ((col + 0.5) * 2) / size;
      const cell = row * size + col;
      if (x * x + y * y > 1) continue;
      inside[cell] = 1;
      let total = 0;
      for (let k = 0; k < n; k += 1) {
        const dx = x - channels[k].x;
        const dy = y - channels[k].y;
        const w = Math.exp(-(dx * dx + dy * dy) / twoSigmaSq);
        weights[cell * n + k] = w;
        total += w;
      }
      if (total > 0) for (let k = 0; k < n; k += 1) weights[cell * n + k] /= total;
    }
  }
  return { size, n, inside, weights };
}

/** Weighted average of `values` at every grid cell; cells outside the head stay 0. */
export function smoothField(model, values, out = new Float32Array(model.size * model.size)) {
  const { n, inside, weights } = model;
  for (let cell = 0; cell < out.length; cell += 1) {
    if (!inside[cell]) { out[cell] = 0; continue; }
    let acc = 0;
    const base = cell * n;
    for (let k = 0; k < n; k += 1) acc += weights[base + k] * values[k];
    out[cell] = acc;
  }
  return out;
}

/** Largest absolute value, rounded up to 1, 2 or 5 times a power of ten. */
export function symmetricLimit(values) {
  const peak = Math.max(...values.map((v) => Math.abs(v)));
  if (!(peak > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(peak));
  const limit = [1, 2, 5, 10].map((m) => m * power).find((candidate) => candidate >= peak * (1 - 1e-9));
  return Number(limit.toPrecision(6));
}

/** Index of the electrode closest to (x, y), or -1 if none is within maxDistance. */
export function nearestChannel(channels, x, y, maxDistance = 0.09) {
  let best = -1;
  let bestSq = maxDistance * maxDistance;
  channels.forEach((channel, i) => {
    const d = (channel.x - x) ** 2 + (channel.y - y) ** 2;
    if (d < bestSq || (best === -1 && d === bestSq)) { best = i; bestSq = d; }
  });
  return best;
}
