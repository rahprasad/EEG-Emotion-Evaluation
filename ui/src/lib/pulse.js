// Animation maths for the hero head, no DOM.

/** Linear blend of two frames of electrode values: t = 0 gives a, t = 1 gives b. */
export function blend(a, b, t, out = new Float32Array(a.length)) {
  for (let i = 0; i < a.length; i += 1) out[i] = a[i] + (b[i] - a[i]) * t;
  return out;
}

/** Electrodes whose size was under the threshold in `prev` and is at or over it in `next`. */
export function crossings(prev, next, threshold) {
  const hits = [];
  for (let i = 0; i < next.length; i += 1) {
    if (Math.abs(next[i]) >= threshold && Math.abs(prev[i]) < threshold) hits.push(i);
  }
  return hits;
}

/** Size and opacity of a ring `ageMs` after it appeared, or null once it is over. */
export function ringAt(ageMs, lifeMs) {
  if (ageMs < 0 || ageMs >= lifeMs) return null;
  const p = ageMs / lifeMs;
  const eased = 1 - (1 - p) ** 3;
  return { scale: eased, alpha: (1 - p) ** 2 };
}
