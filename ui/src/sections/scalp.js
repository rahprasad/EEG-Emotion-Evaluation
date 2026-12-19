// "What the electrodes saw": static scalp maps from all subjects, and a
// replay of one held-out person through the decoder.

import { createHeadMap } from "../charts/headMap.js";
import { createReplayStrip } from "../charts/replayStrip.js";
import { clear, h, onResize, prefersReducedMotion } from "../lib/dom.js";
import { clock, percent, signed } from "../lib/format.js";
import { createPlayer } from "../lib/player.js";
import { pick, writeParam } from "../lib/state.js";
import { symmetricLimit } from "../lib/topomap.js";
import { dataTable, tableView } from "./shared.js";

const REPLAY = "replay";
const REPLAY_LIMIT = 25;       // frames store z-scores times 10; the scale runs to 2.5 SD
const REPLAY_FPS = 6;          // windows hop 0.5 s, so this is 3x real time
const TAB_LABELS = {
  replay: "Replay", contrast_alpha: "Mu, by class", contrast_beta: "Beta, by class",
  pattern_alpha: "Decoder, mu", pattern_beta: "Decoder, beta",
};

const pretty = (name) => name.replace(/_/g, " ");

const BAND_TITLES = { alpha: "Mu rhythm, 8 to 13 Hz", beta: "Beta rhythm, 13 to 30 Hz" };

const ONE_SIDED = 0.9;

// When the decoder gives one answer nearly every time, its accuracy is that
// class's share of the stream and says nothing about skill. Say it in words.
function replayVerdict(r) {
  const shares = r.predicted_share ?? [];
  const top = shares.indexOf(Math.max(...shares));
  if (top < 0 || shares[top] < ONE_SIDED) {
    return `The decoder was right in ${percent(r.accuracy, 1)} of windows. Guessing the more common class gets ${percent(Math.max(...(r.truth_share ?? [0.5])), 1)}.`;
  }
  const name = pretty(r.class_names[top]);
  const always = shares[top] >= 0.999 ? "every window" : `${percent(shares[top], 0)} of windows`;
  return `For this person the decoder answered "${name}" in ${always}. Its ${percent(r.accuracy, 1)} accuracy is just the share of ${name} windows in the recording, not skill. The likely cause is a per-person offset: this signal sits far enough from the training group that the decoder lands on one side of its boundary and stays there. That explanation has not been tested here.`;
}

function replayCaption(topo) {
  const r = topo.replay;
  return ["Replay: one person the decoder never saw", [
    `The decoder was trained on the other ${r.n_train_subjects} people. Person ${r.subject}'s recording is fed through it in ${r.window_s} second windows, a new one every ${r.hop_s} seconds.${r.preselected ? " This person was picked before any result was known." : ""}`,
    `The map is mu power in the current window, relative to each electrode's own average and to the whole scalp in that window. ${replayVerdict(r)}`,
  ]];
}

const valueAt = (map, channels, name) => {
  const index = channels.findIndex((c) => c.name === name);
  return index < 0 ? null : map.values[index];
};

// The lateralisation sentence is written from the numbers, and only for the
// left-hand / right-hand task it applies to.
function lateralisation(map, topo) {
  const [low, high] = topo.class_names;
  const c3 = valueAt(map, topo.channels, "C3");
  const c4 = valueAt(map, topo.channels, "C4");
  if (low !== "left_hand" || high !== "right_hand" || c3 === null || c4 === null) return null;
  const peak = Math.max(...map.values.map(Math.abs));
  const found = c3 < 0 && c4 > 0
    ? "That is the direction measured here"
    : "That direction does not show cleanly here";
  return `Textbook expectation: imagining a hand quiets this rhythm over the motor cortex on the opposite side, so for right minus left C3 (left side) should be negative and C4 (right side) positive. ${found}: C3 is ${signed(c3, 1)}% and C4 is ${signed(c4, 1)}%. The largest difference anywhere on the scalp is ${peak.toFixed(1)}%, averaged over people and not corrected for testing ${map.values.length} electrodes.`;
}

function captionFor(view, topo) {
  if (view === REPLAY) return replayCaption(topo);
  const [low, high] = topo.class_names.map(pretty);
  const map = topo.maps.find((m) => m.id === view);
  const band = BAND_TITLES[view.split("_")[1]] ?? map.band;
  if (map.kind === "data") {
    return [`${band}: ${high} minus ${low}`, [
      `Power in this band for ${high}, minus ${low}. The difference is taken inside each of ${map.n_subjects} people and then averaged, so a person's overall signal level cancels.`,
      lateralisation(map, topo),
    ].filter(Boolean)];
  }
  return [`${band}: what the band-power decoder responds to`, [
    `The decoder's weights, converted to an activation pattern so they can be read as a map. Red means more power there pushes the decision toward ${high}.`,
    `One model fit on all ${map.n_subjects} people at once. It describes the decoder. It is not a held-out result.`,
  ]];
}

function readoutItem(label, value) {
  return h("div", { class: "readout__item" }, h("div", { class: "readout__label", text: label }), h("div", { class: "readout__value", text: value }));
}

function mapReadout(map, channels) {
  const unit = map.unit.startsWith("%") ? "%" : "";
  const fmt = (v) => `${signed(v, unit ? 1 : 3)}${unit}`;
  const order = map.values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const [lowV, lowI] = order[0];
  const [highV, highI] = order[order.length - 1];
  const named = [["C3", "C3, left motor area"], ["C4", "C4, right motor area"]]
    .map(([name, label]) => [label, valueAt(map, channels, name)])
    .filter(([, value]) => value !== null)                       // montages without C3 / C4
    .map(([label, value]) => readoutItem(label, fmt(value)));
  return h("div", { class: "readout" },
    ...named,
    readoutItem(`Highest: ${channels[highI].name}`, fmt(highV)),
    readoutItem(`Lowest: ${channels[lowI].name}`, fmt(lowV)));
}

function electrodeTable(map, channels) {
  const rows = channels.map((c, i) => [c.name, signed(map.values[i], map.unit.startsWith("%") ? 2 : 4), ...(map.t ? [signed(map.t[i], 2)] : [])]);
  return tableView("Table view: all 64 electrodes",
    dataTable(`${map.label}, ${map.band}.`, ["electrode", map.unit, ...(map.t ? ["t across people"] : [])], rows));
}

function frameTable(replay) {
  const names = replay.class_names.map(pretty);
  const rows = replay.frames.map((f) => [clock(f.t), names[f.truth], names[f.pred], f.p.toFixed(2), f.ms.toFixed(1)]);
  return tableView("Table view: every decode window",
    dataTable("One row per window.", ["time", "imagined", "decoder", `P(${names[1]})`, "decode ms"], rows));
}

function buildReplay(topo, headMap, onFrameInfo) {
  const { frames, class_names: classes, latency_ms: latency } = topo.replay;
  const names = classes.map(pretty);
  const canvas = h("canvas", { role: "img", "aria-label": "Timeline of imagined class, decoder output and decoder probability. The table view lists every window." });
  const strip = createReplayStrip(canvas, frames);
  const slider = h("input", { type: "range", min: 0, max: frames.length - 1, value: 0, step: 1, "aria-label": "Replay position" });
  const time = h("span", { class: "replay__time" });
  const button = h("button", { class: "icon-btn", type: "button", text: "Play" });
  const live = h("div", { class: "readout" });

  function show(index) {
    const frame = frames[index];
    headMap.draw(frame.z, REPLAY_LIMIT);
    strip.draw(index);
    slider.value = String(index);
    time.textContent = `${clock(frame.t)} / ${clock(frames[frames.length - 1].t)}`;
    clear(live).append(
      readoutItem("Imagined", names[frame.truth]),
      readoutItem(frame.pred === frame.truth ? "Decoder says, correct" : "Decoder says, wrong", names[frame.pred]),
      readoutItem(`P(${names[1]})`, frame.p.toFixed(2)),
      readoutItem("Decode time, p95", `${latency.p95.toFixed(1)} ms`));
    onFrameInfo(index);
  }

  const player = createPlayer({ count: frames.length, fps: REPLAY_FPS, onFrame: show });
  const setPlaying = (on) => { if (on) player.play(); else player.pause(); button.textContent = on ? "Pause" : "Play"; };
  button.addEventListener("click", () => setPlaying(!player.playing));
  slider.addEventListener("input", () => { setPlaying(false); player.seek(Number(slider.value)); });
  const scrub = (event) => { setPlaying(false); player.seek(strip.frameAt(event.clientX)); };
  canvas.addEventListener("pointerdown", (event) => { canvas.setPointerCapture(event.pointerId); scrub(event); });
  canvas.addEventListener("pointermove", (event) => { if (event.buttons) scrub(event); });

  const node = h("div", { class: "replay" },
    live,
    h("div", { class: "replay__controls" }, button, slider, time),
    h("div", { class: "legend" },
      h("span", { class: "legend__item" }, h("span", { class: "swatch swatch--class-a" }), names[0]),
      h("span", { class: "legend__item" }, h("span", { class: "swatch swatch--class-b" }), names[1]),
      h("span", { class: "legend__item", text: `${REPLAY_FPS * topo.replay.hop_s}x real time` })),
    h("div", { class: "strip" },
      h("div", { class: "strip__labels", "aria-hidden": "true" },
        h("span", { text: "imagined" }), h("span", { text: "decoder" }), h("span", { text: `P(${names[1]})` })),
      canvas),
    frameTable(topo.replay));
  return { node, strip, show, player, setPlaying };
}

export function initScalp(topo, tooltip) {
  const body = document.getElementById("scalp-body");
  const views = [REPLAY, ...topo.maps.map((m) => m.id)];
  const canvas = h("canvas", { class: "topomap", width: 520, height: 560, role: "img" });
  const scale = { lo: h("span"), hi: h("span"), unit: h("span", { class: "scale__unit" }) };
  const headMap = createHeadMap(canvas, topo.channels);
  const tabs = h("div", { class: "view-tabs", role: "group", "aria-label": "Map" });
  const panel = h("div", { class: "scalp__panel" });
  const state = { view: pick(new URLSearchParams(window.location.search), "map", views, REPLAY), frame: 0 };
  const replay = buildReplay(topo, headMap, (index) => { state.frame = index; });

  function current() {
    if (state.view === REPLAY) return { values: topo.replay.frames[state.frame].z.map((v) => v / 10), limit: REPLAY_LIMIT / 10, unit: "SD" };
    const map = topo.maps.find((m) => m.id === state.view);
    return { values: map.values, limit: symmetricLimit(map.values), unit: map.unit };
  }

  function select(view) {
    replay.setPlaying(false);
    state.view = view;
    writeParam("map", view);
    for (const tab of tabs.children) tab.setAttribute("aria-pressed", String(tab.dataset.view === view));
    const [title, paragraphs] = captionFor(view, topo);
    const caption = h("div", { class: "view-caption" }, h("h3", { text: title }), paragraphs.map((text) => h("p", { text })));
    const { limit, unit } = current();
    scale.lo.textContent = signed(-limit, limit < 1 ? 2 : 1);
    scale.hi.textContent = signed(limit, limit < 1 ? 2 : 1);
    scale.unit.textContent = view === REPLAY ? "standard deviations from this electrode's usual level" : unit;
    canvas.setAttribute("aria-label", `Scalp map, ${title}. Values are in the table view.`);
    if (view === REPLAY) {
      clear(panel).append(tabs, caption, replay.node);
      replay.strip.resize();
      replay.show(state.frame);
    } else {
      const map = topo.maps.find((m) => m.id === view);
      headMap.draw(map.values, limit);
      clear(panel).append(tabs, caption, mapReadout(map, topo.channels), electrodeTable(map, topo.channels));
    }
  }

  views.forEach((view) => tabs.append(h("button", { class: "chip", type: "button", "data-view": view, "aria-pressed": "false",
    text: TAB_LABELS[view] ?? view, onclick: () => select(view) })));

  canvas.addEventListener("pointermove", (event) => {
    const index = headMap.pick(event.clientX, event.clientY);
    const { values, limit, unit } = current();
    const scaleBy = state.view === REPLAY ? 10 : 1;
    headMap.draw(values.map((v) => v * scaleBy), limit * scaleBy, index);
    if (index < 0) { tooltip.hide(); return; }
    const strong = h("span", { class: "tooltip__value", text: `${signed(values[index], limit < 1 ? 3 : 1)} ${unit.startsWith("%") ? "%" : unit === "SD" ? "SD" : ""}`.trim() });
    tooltip.show(h("div", {}, strong, `electrode ${topo.channels[index].name}`), event.clientX, event.clientY);
  });
  canvas.addEventListener("pointerleave", () => {
    tooltip.hide();
    const { values, limit } = current();
    const scaleBy = state.view === REPLAY ? 10 : 1;
    headMap.draw(values.map((v) => v * scaleBy), limit * scaleBy);
  });

  body.append(
    h("div", { class: "head-card" }, canvas,
      h("div", { class: "scale" }, scale.lo, h("span", { class: "scale__bar", "aria-hidden": "true" }), scale.hi, scale.unit)),
    panel);
  onResize(canvas.parentElement, () => { headMap.resize(); if (state.view === REPLAY) replay.strip.resize(); });
  select(state.view);
  if (state.view === REPLAY && !prefersReducedMotion()) {
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting && replay.player.playing) replay.setPlaying(false);
    });
    observer.observe(body);
  }
}
