// One dot per held-out person: the spread that a pooled accuracy hides.

import { s } from "../lib/dom.js";
import { accuracy } from "../lib/format.js";
import { hashUnit, linear, paddedExtent, ticks } from "../lib/scale.js";
import { chanceFor, seriesColor } from "./protocolChart.js";

const ROW = 46;
const MARGIN = { top: 22, right: 14, bottom: 34, left: 96 };
const REACH = 18;

function pooled(folds) {
  const n = folds.reduce((sum, f) => sum + f.n, 0);
  return folds.reduce((sum, f) => sum + f.acc * f.n, 0) / n;
}

export function subjectSummary(folds, chance) {
  const sorted = folds.map((f) => f.acc).sort((a, b) => a - b);
  const mid = sorted.length / 2;
  const median = sorted.length % 2 ? sorted[Math.floor(mid)] : (sorted[mid - 1] + sorted[mid]) / 2;
  return { min: sorted[0], median, max: sorted[sorted.length - 1],
           atOrBelowChance: sorted.filter((v) => v <= chance).length, n: sorted.length };
}

function buildDots(dataset, protocol, x) {
  const dots = [];
  dataset.models.forEach((model, row) => {
    const mid = MARGIN.top + row * ROW + ROW / 2;
    dataset.folds[model.id][protocol].forEach((fold, i) => {
      dots.push({ cx: x(fold.acc), cy: mid + (hashUnit(i, row) - 0.5) * (ROW - 16), fold, model, row });
    });
  });
  return dots;
}

function axisLayer(chance, width, height, x, domain, models) {
  const g = s("g", { "aria-hidden": "true" });
  for (const tick of ticks(domain[0], domain[1], width < 520 ? 4 : 8)) {
    g.append(
      s("line", { class: "gridline", x1: x(tick), x2: x(tick), y1: MARGIN.top, y2: height - MARGIN.bottom }),
      s("text", { x: x(tick), y: height - MARGIN.bottom + 18, "text-anchor": "middle", text: tick.toFixed(1) }),
    );
  }
  models.forEach((model, row) => {
    g.append(s("text", { class: "label-strong", x: MARGIN.left - 12, y: MARGIN.top + row * ROW + ROW / 2 + 4, "text-anchor": "end", text: model.short }));
  });
  g.append(
    s("line", { class: "reference", x1: x(chance), x2: x(chance), y1: MARGIN.top - 6, y2: height - MARGIN.bottom }),
    s("text", { x: x(chance) + 5, y: MARGIN.top - 8, text: `chance ${accuracy(chance)}` }),
  );
  return g;
}

function tooltipContent(dot) {
  const wrap = document.createElement("div");
  const strong = document.createElement("span");
  strong.className = "tooltip__value";
  strong.textContent = accuracy(dot.fold.acc);
  wrap.append(strong, `${dot.model.short} · person ${dot.fold.id.replace("sub", "")} · ${dot.fold.n} trials`);
  return wrap;
}

function attachHover(svg, dots, marks, tooltip) {
  let active = -1;
  const setActive = (index) => {
    if (active >= 0) marks[active].classList.remove("is-active");
    active = index;
    if (active >= 0) marks[active].classList.add("is-active");
  };
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    let best = -1;
    let bestSq = REACH * REACH;
    dots.forEach((dot, i) => {
      const d = (dot.cx - px) ** 2 + (dot.cy - py) ** 2;
      if (d < bestSq) { best = i; bestSq = d; }
    });
    setActive(best);
    if (best >= 0) tooltip.show(tooltipContent(dots[best]), event.clientX, event.clientY);
    else tooltip.hide();
  });
  svg.addEventListener("pointerleave", () => { setActive(-1); tooltip.hide(); });
}

export function renderSubjectStrip(container, dataset, protocol, tooltip, width) {
  const all = dataset.models.flatMap((m) => dataset.folds[m.id][protocol].map((f) => f.acc));
  const domain = paddedExtent([...all, chanceFor(dataset, protocol)], 0.1, 0.01);
  const height = MARGIN.top + dataset.models.length * ROW + MARGIN.bottom;
  const x = linear(domain, [MARGIN.left, width - MARGIN.right]);
  const dots = buildDots(dataset, protocol, x);
  const marks = dots.map((dot) => s("circle", { class: "point strip-dot", cx: dot.cx, cy: dot.cy, r: 4, fill: seriesColor(dot.row) }));
  const pooledMarks = dataset.models.map((model, row) => {
    const px = x(pooled(dataset.folds[model.id][protocol]));
    const y0 = MARGIN.top + row * ROW + 4;
    return s("line", { class: "pooled", x1: px, x2: px, y1: y0, y2: y0 + ROW - 8 });
  });
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img",
    "aria-label": `Accuracy for each held-out person in ${dataset.title}. Summary values are in the table view below.` },
    axisLayer(chanceFor(dataset, protocol), width, height, x, domain, dataset.models), marks, pooledMarks);
  attachHover(svg, dots, marks, tooltip);
  container.replaceChildren(svg);
}
