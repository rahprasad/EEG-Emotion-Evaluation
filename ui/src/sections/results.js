// Results: dataset tabs, accuracy by split, what each test set had seen,
// class balance, and the per-person spread under leave-one-subject-out.

import { chanceFor, renderProtocolChart, seriesColor } from "../charts/protocolChart.js";
import { renderSubjectStrip, subjectSummary } from "../charts/subjectStrip.js";
import { classesUnequal, noSkill } from "../lib/balance.js";
import { clear, h, onResize } from "../lib/dom.js";
import { accuracy, integer, percent, points } from "../lib/format.js";
import { pick, writeParam } from "../lib/state.js";
import { KIND_TAG, dataTable, statusBadge, tableView } from "./shared.js";

const COMMANDS = {
  faced: "python scripts/run_eval.py --dataset faced --faced-root data/faced --valence",
  dreamer_valence: "python scripts/run_eval.py --dataset dreamer --dreamer-path data/dreamer/DREAMER.mat",
};

const KIND_LABEL = {
  real: "real recordings", real_copy: "real recordings, third-party copy",
  synthetic: "synthetic data", simulated: "simulated on a real design",
};
const REAL_KINDS = new Set(["real", "real_copy"]);

function seriesName(model, index) {
  return { node: h("span", { title: model.label }, h("span", { class: "series-key", style: { background: seriesColor(index) } }), model.short) };
}

function accuracyTable(dataset, info) {
  const extras = [];
  if (dataset.inflation) extras.push({ text: "naive − LOSO", key: "inflation" });
  if (dataset.stimulus_leak) extras.push({ text: "stim seen − stim out", key: "stimulus_leak" });
  const head = ["model", ...dataset.protocols.map((p) => info[p].short), ...extras.map((e) => ({ text: e.text, class: "col-delta" }))];
  const rows = dataset.models.map((model, index) => [
    seriesName(model, index),
    ...dataset.protocols.map((p) => accuracy(dataset.accuracy[model.id][p])),
    ...extras.map((e) => ({ text: points(dataset[e.key][model.id]), class: "col-delta" })),
  ]);
  const perSplit = dataset.chance_by_protocol;
  if (perSplit) {
    rows.push([{ text: "chance for that split's test set", class: "row-note" },
      ...dataset.protocols.map((p) => ({ text: perSplit[p] ? accuracy(perSplit[p].chance) : "", class: "row-note" })),
      ...extras.map(() => ({ text: "", class: "col-delta" }))]);
  }
  const caption = perSplit
    ? "Pooled accuracy. The last row is the majority-class rate of each split's own test set."
    : `Pooled accuracy. Chance is ${accuracy(dataset.chance)}.`;
  return dataTable(caption, head, rows);
}

/** Balanced accuracy, shown outright when classes are unequal and folded away when they are even. */
function balancedBlock(dataset, info) {
  const balanced = dataset.balanced_accuracy;
  if (!balanced) return null;
  const floor = accuracy(noSkill(dataset.n_classes));
  const head = ["model", ...dataset.protocols.map((p) => info[p].short)];
  const rows = dataset.models.filter((model) => balanced[model.id]).map((model, index) => [
    seriesName(model, index), ...dataset.protocols.map((p) => accuracy(balanced[model.id][p]))]);
  const table = dataTable(`Balanced accuracy. ${floor} means no skill.`, head, rows);
  if (!classesUnequal(dataset)) return tableView("Table view: balanced accuracy (the average of each class's recall)", table);
  return h("div", { class: "balanced" },
    h("p", { class: "card__note" }, "The classes are unequal here, so read accuracy against the chance row and next to balanced accuracy, ",
      "the average of each class's recall. A model with no skill that does not always answer the larger class scores below chance ",
      `on accuracy and ${floor} on balanced accuracy.`),
    h("div", { class: "table-wrap" }, table));
}

function leakTable(dataset, info) {
  const withStimuli = dataset.protocols.some((p) => dataset.leakage[p].stimuli !== null);
  const head = ["split", "blocks", "people", ...(withStimuli ? ["clips"] : [])];
  const rows = dataset.protocols.map((p) => {
    const leak = dataset.leakage[p];
    return [info[p].label, percent(leak.blocks), percent(leak.subjects), ...(withStimuli ? [percent(leak.stimuli)] : [])];
  });
  return dataTable("Share of the test set's blocks, people and clips that were also in training.", head, rows);
}

function balanceCard(dataset) {
  if (!dataset.balance) return null;
  const spread = dataset.subject_majority;
  return h("div", { class: "card" },
    h("h3", { class: "card__title", text: "Class balance" }),
    h("p", { class: "card__sub", text: "Chance is the largest share. An accuracy below it is worse than always guessing that class." }),
    h("div", { class: "balance__bar", "aria-hidden": "true" },
      dataset.balance.map((c) => h("span", { class: "balance__seg", style: { "flex-grow": String(c.n) } }))),
    dataTable("Trials per class.", ["class", "trials", "share"],
      dataset.balance.map((c) => [c.name.replace("_", " "), integer(c.n), percent(c.fraction, 1)])),
    spread ? h("p", { class: "card__note" }, "Largest class share per person: lowest ", h("b", { text: percent(spread.min, 0) }),
      ", median ", h("b", { text: percent(spread.median, 0) }), ", highest ", h("b", { text: percent(spread.max, 0) }),
      spread.max - spread.min >= 0.1 ? ". Chance is not the same for everyone." : ".") : null,
    dataset.label_rule ? h("p", { class: "card__note" }, "Labels: ", dataset.label_rule, ".") : null);
}

function stripCard(dataset, tooltip, disposers) {
  if (!dataset.protocols.includes("loso")) return null;
  const chart = h("div", { class: "chart" });
  disposers.push(onResize(chart, (width) => renderSubjectStrip(chart, dataset, "loso", tooltip, width)));
  const rows = dataset.models.map((model, index) => {
    const sum = subjectSummary(dataset.folds[model.id].loso, chanceFor(dataset, "loso"));
    return [seriesName(model, index), accuracy(sum.min), accuracy(sum.median), accuracy(sum.max), `${sum.atOrBelowChance} of ${sum.n}`];
  });
  return h("div", { class: "card" },
    h("h3", { class: "card__title", text: "Leave one subject out, person by person" }),
    h("p", { class: "card__sub", text: "Each dot is one held-out person. The bar is the pooled accuracy. A pooled number can look fine while many people sit at chance." }),
    chart,
    tableView("Table view: spread across people",
      dataTable("Accuracy across held-out people.", ["model", "lowest", "median", "highest", "at or below chance"], rows)));
}

function runPanel(dataset, report, tooltip, disposers) {
  const info = report.protocols;
  const chart = h("div", { class: "chart" });
  disposers.push(onResize(chart, (width) => renderProtocolChart(chart, dataset, info, tooltip, width)));
  const legend = h("div", { class: "legend" }, dataset.models.map((model, index) =>
    h("span", { class: "legend__item" }, h("span", { class: "swatch swatch--dot", style: { background: seriesColor(index) } }), model.label)));
  const fact = (label, value) => h("span", { class: "dataset-head__fact" }, `${label} `, h("b", { text: value }));
  return h("div", { class: "results" },
    h("div", { class: "dataset-head" },
      statusBadge(REAL_KINDS.has(dataset.kind) ? "good" : "pending", KIND_LABEL[dataset.kind] ?? dataset.kind),
      fact("role", dataset.role), fact("people", integer(dataset.n_subjects)), fact("trials", integer(dataset.n_trials)),
      fact("chance", accuracy(dataset.chance)),
      h("p", { class: "dataset-head__blurb", text: dataset.blurb })),
    h("div", { class: dataset.protocols.length > 4 ? "results__top results__top--wide" : "results__top" },
      h("div", { class: "card" },
        h("h3", { class: "card__title", text: "Accuracy by split" }),
        h("p", { class: "card__sub", text: "Left to right the split gets stricter. Within subject trains one model per person, so it sits apart." }),
        legend, chart, h("div", { class: "table-wrap" }, accuracyTable(dataset, info)), balancedBlock(dataset, info)),
      h("div", { class: "results__side" },
        h("div", { class: "card" },
          h("h3", { class: "card__title", text: "What the test set had already seen" }),
          h("div", { class: "table-wrap" }, leakTable(dataset, info))),
        balanceCard(dataset))),
    stripCard(dataset, tooltip, disposers));
}

function pendingPanel(dataset) {
  return h("div", { class: "pending" },
    statusBadge("pending", "not run"),
    h("h3", { text: dataset.title }),
    h("p", { text: dataset.blurb }),
    COMMANDS[dataset.id] ? h("p", {}, "Once the data is in place: ", h("code", { text: COMMANDS[dataset.id] })) : null);
}

export function initResults(report, tooltip) {
  const tabs = document.getElementById("dataset-tabs");
  const body = document.getElementById("results-body");
  const ids = report.datasets.map((d) => d.id);
  let disposers = [];

  function select(id) {
    disposers.forEach((dispose) => dispose());
    disposers = [];
    const dataset = report.datasets.find((d) => d.id === id);
    writeParam("data", id);
    for (const tab of tabs.children) {
      const on = tab.dataset.id === id;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
    }
    body.setAttribute("aria-labelledby", `data-tab-${id}`);
    clear(body).append(dataset.status === "run" ? runPanel(dataset, report, tooltip, disposers) : pendingPanel(dataset));
  }

  report.datasets.forEach((dataset) => {
    tabs.append(h("button", { class: "chip", type: "button", role: "tab", id: `data-tab-${dataset.id}`, "data-id": dataset.id,
      "aria-controls": "results-body", onclick: () => select(dataset.id) },
      dataset.title, h("span", { class: "chip__tag", text: dataset.status === "run" ? (KIND_TAG[dataset.kind] ?? dataset.kind) : "not run" })));
  });
  tabs.addEventListener("keydown", (event) => {
    const delta = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!delta) return;
    event.preventDefault();
    const current = ids.indexOf(tabs.querySelector('[aria-selected="true"]').dataset.id);
    const next = ids[(current + delta + ids.length) % ids.length];
    select(next);
    document.getElementById(`data-tab-${next}`).focus();
  });
  select(pick(new URLSearchParams(window.location.search), "data", ids, ids[0]));
}
