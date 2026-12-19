// Accuracy by split: one line per model along the ladder of protocols that
// share a training population, with within-subject set apart because it
// answers a different question.

import { s } from "../lib/dom.js";
import { accuracy } from "../lib/format.js";
import { linear, paddedExtent, ticks } from "../lib/scale.js";

const SERIES_VARS = ["--series-1", "--series-2", "--series-3"];
const OFF_AXIS = "within_subject";
const ASIDE_GAP = 0.4;          // slots of air between the ladder and the aside
const MARGIN = { top: 26, right: 12, bottom: 46, left: 40 };

export function seriesColor(index) {
  return `var(${SERIES_VARS[index % SERIES_VARS.length]})`;
}

// Each split is scored against the majority-class rate of its own test set.
// Older reports only carry the dataset-wide rate, which is then used for all.
export function chanceFor(dataset, protocol) {
  return dataset.chance_by_protocol?.[protocol]?.chance ?? dataset.chance;
}

// Runs of neighbouring protocols with the same chance, so the reference line
// is drawn once per run and labelled where it changes.
export function chanceRuns(dataset, protocols) {
  const runs = [];
  for (const protocol of protocols) {
    const value = chanceFor(dataset, protocol);
    const last = runs[runs.length - 1];
    if (last && Math.abs(last.value - value) < 5e-4) last.protocols.push(protocol);
    else runs.push({ value, protocols: [protocol] });
  }
  return runs;
}

function layout(dataset, width) {
  const ladder = dataset.protocols.filter((p) => p !== OFF_AXIS);
  const hasAside = dataset.protocols.includes(OFF_AXIS);
  const height = width < 480 ? 280 : 340;
  const plotW = width - MARGIN.left - MARGIN.right;
  const slot = plotW / (ladder.length + (hasAside ? 1 + ASIDE_GAP : 0));
  const xOf = Object.fromEntries(ladder.map((p, i) => [p, MARGIN.left + (i + 0.5) * slot]));
  if (hasAside) xOf[OFF_AXIS] = MARGIN.left + (ladder.length + ASIDE_GAP + 0.5) * slot;
  const values = dataset.models.flatMap((m) => dataset.protocols.map((p) => dataset.accuracy[m.id][p]));
  const domain = paddedExtent([...values, ...dataset.protocols.map((p) => chanceFor(dataset, p))]);
  const y = linear(domain, [height - MARGIN.bottom, MARGIN.top]);
  return { ladder, hasAside, height, slot, xOf, domain, y };
}

/**
 * Vertical offset for a chance label: above the line unless a data point sits
 * in that band, then below it. `pointYs` are the pixel heights of the points
 * drawn where the label goes. Above wins when both bands are taken.
 */
export function chanceLabelOffset(yChance, pointYs) {
  const above = pointYs.some((y) => y >= yChance - 20 && y <= yChance + 3);
  const below = pointYs.some((y) => y >= yChance - 3 && y <= yChance + 20);
  return above && !below ? 15 : -6;
}

function axisLayer(dataset, width, lay, info) {
  const g = s("g", { "aria-hidden": "true" });
  if (lay.hasAside) {
    const x0 = lay.xOf[OFF_AXIS] - lay.slot / 2;
    g.append(
      s("rect", { class: "aside-band", x: x0, y: MARGIN.top - 18, width: lay.slot, height: lay.height - MARGIN.bottom - MARGIN.top + 18, rx: 4 }),
      s("text", { x: x0 + lay.slot / 2, y: MARGIN.top - 6, "text-anchor": "middle", text: lay.slot < 76 ? "separate" : "different question" }),
    );
  }
  for (const tick of ticks(lay.domain[0], lay.domain[1], 5)) {
    g.append(
      s("line", { class: "gridline", x1: MARGIN.left, x2: width - MARGIN.right, y1: lay.y(tick), y2: lay.y(tick) }),
      s("text", { x: MARGIN.left - 8, y: lay.y(tick) + 4, "text-anchor": "end", text: tick.toFixed(2) }),
    );
  }
  g.append(s("line", { class: "axis", x1: MARGIN.left, x2: width - MARGIN.right, y1: lay.height - MARGIN.bottom, y2: lay.height - MARGIN.bottom }));
  for (const protocol of dataset.protocols) {
    const words = info[protocol].short.split(" ");
    const label = s("text", { x: lay.xOf[protocol], y: lay.height - MARGIN.bottom + 18, "text-anchor": "middle", class: "label-strong" });
    words.forEach((word, i) => label.append(s("tspan", { x: lay.xOf[protocol], dy: i === 0 ? 0 : 14, text: word })));
    g.append(label);
  }
  const drawRun = (run) => {
    const x1 = lay.xOf[run.protocols[0]] - lay.slot / 2;
    const x2 = lay.xOf[run.protocols[run.protocols.length - 1]] + lay.slot / 2;
    const yChance = lay.y(run.value);
    // the label starts at the left edge of the run's first slot, so only that slot's points can sit under it
    const nearby = lay.slot < 190 ? dataset.models.map((m) => lay.y(dataset.accuracy[m.id][run.protocols[0]])) : [];
    g.append(
      s("line", { class: "reference", x1, x2, y1: yChance, y2: yChance }),
      s("text", { x: x1 + 4, y: yChance + chanceLabelOffset(yChance, nearby), text: `chance ${accuracy(run.value)}` }),
    );
  };
  chanceRuns(dataset, lay.ladder).forEach(drawRun);
  if (lay.hasAside) drawRun({ value: chanceFor(dataset, OFF_AXIS), protocols: [OFF_AXIS] });
  return g;
}

function seriesLayer(dataset, lay, info, tooltip) {
  const g = s("g");
  dataset.models.forEach((model, index) => {
    const color = seriesColor(index);
    const path = lay.ladder.map((p, i) => `${i ? "L" : "M"}${lay.xOf[p]},${lay.y(dataset.accuracy[model.id][p])}`).join(" ");
    g.append(s("path", { class: "series-line", d: path, stroke: color }));
  });
  dataset.models.forEach((model, index) => {
    for (const protocol of dataset.protocols) {
      const value = dataset.accuracy[model.id][protocol];
      const cx = lay.xOf[protocol];
      const cy = lay.y(value);
      const describe = `${model.short}, ${info[protocol].label}: ${accuracy(value)}, chance ${accuracy(chanceFor(dataset, protocol))}`;
      const point = s("circle", { class: "point", cx, cy, r: 5, fill: seriesColor(index) });
      const show = () => { point.classList.add("is-active"); tooltip.showAt(tooltipContent(model, index, info[protocol], value), point); };
      const hide = () => { point.classList.remove("is-active"); tooltip.hide(); };
      const hit = s("circle", { class: "hit", cx, cy, r: 13, tabindex: 0, role: "img", "aria-label": describe,
        onpointerenter: show, onpointerleave: hide, onfocus: show, onblur: hide });
      g.append(hit, point);
    }
  });
  return g;
}

function tooltipContent(model, index, protocol, value) {
  const wrap = document.createElement("div");
  const strong = document.createElement("span");
  strong.className = "tooltip__value";
  strong.textContent = accuracy(value);
  const row = document.createElement("span");
  row.className = "tooltip__row";
  const key = document.createElement("span");
  key.className = "tooltip__key";
  key.style.background = seriesColor(index);
  row.append(key, `${model.short} · ${protocol.label}`);
  wrap.append(strong, row);
  return wrap;
}

export function renderProtocolChart(container, dataset, info, tooltip, width) {
  const lay = layout(dataset, width);
  const title = `Accuracy by split for ${dataset.title}. Values are in the table below.`;
  const svg = s("svg", { viewBox: `0 0 ${width} ${lay.height}`, width, height: lay.height, role: "group", "aria-label": title },
    axisLayer(dataset, width, lay, info),
    seriesLayer(dataset, lay, info, tooltip));
  container.replaceChildren(svg);
}
