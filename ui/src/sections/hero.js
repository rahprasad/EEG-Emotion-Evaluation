// Hero: three headline figures and a looping replay of the held-out subject.

import { createPulseMap } from "../charts/pulseMap.js";
import { h, onResize, prefersReducedMotion } from "../lib/dom.js";
import { points } from "../lib/format.js";
import { blend, crossings } from "../lib/pulse.js";

const HERO_FPS = 8;               // recorded windows shown per second
const HERO_LIMIT = 25;            // frames store standard deviations times 10; the scale tops out at 2.5 SD
const PULSE_AT = 20;              // an electrode sends a ring when it passes 2 SD
const RING_LIFE_MS = 1100;
const MAX_RINGS = 48;

function largest(byModel) {
  return Object.entries(byModel).reduce((best, entry) => (entry[1] > best[1] ? entry : best));
}

function stat(label, value, note, muted = false) {
  const [figure, unit] = muted ? [value, ""] : value.split(" ");
  return h("div", { class: "stat" },
    h("p", { class: "stat__label", text: label }),
    h("p", { class: `stat__value${muted ? " stat__value--muted" : ""}` }, figure, unit ? h("span", { class: "stat__unit", text: ` ${unit}` }) : null),
    h("p", { class: "stat__note", text: note }));
}

function inflationStat(dataset, label, note) {
  if (!dataset.inflation || !Object.keys(dataset.inflation).length) return null;   // run without naive or LOSO
  const [modelId, value] = largest(dataset.inflation);
  const model = dataset.models.find((m) => m.id === modelId);
  return stat(label, points(value), `${note} Largest gap of ${dataset.models.length} models: ${model.short.toLowerCase()}.`);
}

export function initHeroStats(report) {
  const byId = Object.fromEntries(report.datasets.map((d) => [d.id, d]));
  const row = document.getElementById("hero-stats");
  if (byId.synthetic?.status === "run") {
    const node = inflationStat(byId.synthetic, "Synthetic data with a planted leak",
      "Naive split over leave-one-subject-out. The gap is built in; this shows the harness finds it.");
    if (node) row.append(node);
  }
  if (byId.physionet_mi?.status === "run") {
    const node = inflationStat(byId.physionet_mi, `Real motor imagery, ${byId.physionet_mi.n_subjects} people`,
      "The control: here identity does not predict the label, so there is nothing to inflate.");
    if (node) row.append(node);
  }
  // Real emotion recordings: FACED if it has been run, otherwise DREAMER. Both are third-party copies.
  const emotion = [byId.faced_hf_valence, byId.dreamer_hf_valence].find((d) => d?.status === "run");
  const emotionStat = emotion
    ? inflationStat(emotion, `Real emotion recordings, ${emotion.n_subjects} people`,
      `${emotion.title}, third-party copy. Naive split over leave-one-subject-out; the stimulus holdout is in the results.`)
    : null;
  if (emotionStat) {
    row.append(emotionStat);
    return;
  }
  const pending = report.datasets.filter((d) => d.status === "pending").map((d) => d.title);
  if (pending.length) {
    row.append(stat("Real emotion data", "Not run", `${pending.join(" and ")}: loaders written, data access pending.`, true));
  }
}

export function initHeroMap(topo) {
  const canvas = document.getElementById("hero-map");
  const caption = document.getElementById("hero-caption");
  const { frames, subject } = topo.replay;
  const map = createPulseMap(canvas, topo.channels);
  const values = Float32Array.from(frames[0].z);
  onResize(canvas.parentElement, () => map.resize());
  map.draw(values, HERO_LIMIT);

  const moving = !prefersReducedMotion();
  caption.textContent = `Person ${subject} of ${topo.n_subjects}, never seen by the decoder, imagining moving a hand. `
    + `Each dot is one of ${topo.channels.length} electrodes on the scalp, seen from above with the nose at the top. `
    + "Red means the rhythm there is stronger than usual for that spot, blue weaker. "
    + (moving
      ? `A ring marks an electrode that moved more than ${PULSE_AT / 10} standard deviations from its usual level. Replayed at ${HERO_FPS * topo.replay.hop_s}x speed. `
      : "Motion is off, so this is one still moment. ")
    + "These are electrodes, not neurons: EEG cannot see single cells.";
  if (!moving) return;

  let rings = [];
  let position = 0;
  let shown = 0;
  let last = 0;
  let handle = null;

  function tick(now) {
    position = (position + (Math.max(0, Math.min(now - last, 100)) * HERO_FPS) / 1000) % frames.length;   // a frame's timestamp can predate the restart
    last = now;
    const index = Math.floor(position);
    if (index !== shown) {
      for (const electrode of crossings(frames[shown].z, frames[index].z, PULSE_AT)) {
        rings.push({ electrode, born: now, sign: Math.sign(frames[index].z[electrode]) });
      }
      shown = index;
    }
    rings = rings.filter((ring) => now - ring.born < RING_LIFE_MS).slice(-MAX_RINGS);
    blend(frames[index].z, frames[(index + 1) % frames.length].z, position - index, values);
    map.draw(values, HERO_LIMIT, rings, now, RING_LIFE_MS);
    handle = requestAnimationFrame(step);
  }

  function step(now) {
    try {
      tick(now);
    } catch (error) {
      handle = null;          // so the observer can restart the loop the next time the head scrolls into view
      throw error;
    }
  }

  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting && handle === null) {
      last = performance.now();
      handle = requestAnimationFrame(step);
    } else if (!entry.isIntersecting && handle !== null) {
      cancelAnimationFrame(handle);
      handle = null;
    }
  }).observe(canvas);
}
