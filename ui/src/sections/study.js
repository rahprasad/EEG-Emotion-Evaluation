// The study in four steps: what was given, what is tested, the data, the result.
// The prose is in index.html. Everything with a number in it is built here
// from the exported report.

import { clear, h } from "../lib/dom.js";
import { integer, points } from "../lib/format.js";
import { ladder, safeLink, spanText, summaryOrder, unflaggedNull } from "../lib/study.js";
import { KIND_TAG, dataTable, statusBadge } from "./shared.js";

const RULES = {
  naive_trial: ["Shuffle every slice", "Slices are dealt at random into study and exam."],
  block_kfold: ["Keep each viewing whole", "All slices from one viewing of a clip go to the same side."],
  loso: ["Exam on a new person", "One person is held back entirely and becomes the exam."],
  loso_stimulus: ["New person, new clips", "The exam is a held-back person watching clips nobody studied."],
};
const SHORTCUTS = [["viewing", "Same viewing"], ["person", "Same person"], ["clip", "Same clip"]];

const aside = (text) => h("p", { class: "step__aside", text });
const resultsLink = (dataset) => `?data=${encodeURIComponent(dataset.id)}#results`;

function models(report) {
  return (report.models ?? []).map((model) =>
    h("li", {}, h("strong", { text: model.short }), h("span", { text: model.source })));
}

function sourceCell(entry, first) {
  const link = safeLink(entry.url);
  // one link per paper, on its first row, so a list of links does not repeat it
  const name = first && link
    ? h("a", { class: "rule__name", href: link, rel: "noreferrer", text: `${entry.recording}, ${entry.source}` })
    : h("span", { class: "rule__name", text: entry.recording });
  return { node: h("span", { class: "rule" }, name, h("span", { class: "rule__what", text: first ? `${entry.checked}.` : entry.source })) };
}

function publishedRows(entry) {
  return (entry.figures ?? []).filter((figure) => Number.isFinite(figure.value)).map((figure, i) => [
    sourceCell(entry, i === 0),
    figure.task,
    { node: h("span", { class: "stage" }, h("span", { class: "stage__value", text: `${figure.approximate ? "about " : ""}${figure.value.toFixed(figure.approximate ? 2 : 3)}` })) },
    { node: h("span", { class: "rule rule--wide" }, h("span", { text: figure.exam }),
      h("span", { class: "rule__what", text: `Shortcuts left open: ${figure.open}.` })) },
  ]);
}

function publishedTable(report) {
  const entries = report.published ?? [];
  const rows = entries.flatMap(publishedRows);
  if (!rows.length) return [aside("No published scores were exported with this report.")];
  const notes = entries.map((entry) =>
    h("p", { class: "step__aside" }, h("strong", { text: `${entry.recording}: ` }), `${entry.method} ${entry.not_a_rerun}`));
  return [
    h("div", { class: "table-wrap" },
      dataTable("Scores published with the two emotion recordings. These are other people's results, not runs from this report.",
        ["Recording and source", "Task", "Published score", "How it was examined"], rows)),
    ...notes,
  ];
}

function ladderTable(report) {
  const run = report.datasets.filter((d) => d.status === "run" && d.protocols.includes("loso_stimulus"));
  const source = run.find((d) => d.id === "synthetic_stim") ?? run[0];
  if (!source) return aside("No run with shared clips has been exported yet.");
  const rows = ladder(source).map((step) => [
    { node: h("span", { class: "rule" }, h("span", { class: "rule__name", text: RULES[step.protocol][0] }),
      h("span", { class: "rule__what", text: RULES[step.protocol][1] })) },
    ...SHORTCUTS.map(([key]) => ({
      node: step.open[key] ? statusBadge("critical", "open") : statusBadge("good", "closed"),
    })),
  ]);
  return h("div", { class: "table-wrap" },
    dataTable(`Which shortcut each exam rule leaves open, loosest rule first. Read from the leakage check of the run "${source.title}".`,
      ["Exam rule", ...SHORTCUTS.map(([, label]) => label)], rows));
}

function dataTableFor(report) {
  const datasets = summaryOrder(report.datasets);
  if (!datasets.length) return [aside("No run in this report has a summary. Re-run scripts/export_ui.py.")];
  const rows = datasets.map((d) => [
    { node: h("a", { href: resultsLink(d), text: d.title }) },
    KIND_TAG[d.kind] ?? d.kind, d.role, integer(d.n_subjects), integer(d.n_trials),
  ]);
  const waiting = report.datasets.filter((d) => d.status === "pending").map((d) => d.title);
  return [
    h("div", { class: "table-wrap" },
      dataTable("Every recording the models were run on. A slice is a few seconds of one person's recording.",
        ["Recording", "Kind", "Why it is here", "People", "Slices"], rows)),
    waiting.length ? aside(`Not run, waiting on access: ${waiting.join("; ")}.`) : null,
  ];
}

function stageCell(stage, missing = "n/a") {
  if (!stage) return { node: h("span", { class: "stage stage--none", text: missing }) };
  return {
    node: h("span", { class: "stage" }, h("span", { class: "stage__value", text: spanText(stage) }),
      stage.at_guessing ? h("span", { class: "stage__flag", text: "at guessing" }) : null),
  };
}

function clipCell(dataset) {
  const head = dataset.headline;
  // "no shared clips" only when the clip rule was not run; a run with no usable chance is "n/a"
  if (!head.clips) return stageCell(null, dataset.protocols.includes("loso_stimulus") ? "n/a" : "no shared clips");
  const cell = stageCell(head.clips);
  if (head.clips_seen) cell.node.append(h("span", { class: "stage__control", text: `with clips seen: ${spanText(head.clips_seen)}` }));
  return cell;
}

function overstatedCell(range, widest) {
  if (!range) return "n/a";
  const [lo, hi] = range;
  const text = points(lo) === points(hi) ? points(hi) : `${points(lo).replace(" pts", "")} to ${points(hi)}`;
  return {
    class: "col-delta",
    node: h("span", { class: "gap" }, h("span", { class: "gap__value", text }),
      h("span", { class: "gap__track", "aria-hidden": "true" },
        h("span", { class: "gap__fill", style: { transform: `scaleX(${Math.max(0, hi) / widest})` } }))),
  };
}

/** Two decimals, or three when chance is small (many classes) and two would hide too much. */
function chanceText(chance) {
  return chance.toFixed(chance < 0.2 ? 3 : 2);
}

function resultsTable(report) {
  const datasets = summaryOrder(report.datasets);
  if (!datasets.length) return [aside("No run in this report has a summary. Re-run scripts/export_ui.py.")];
  const widest = Math.max(0.01, ...datasets.map((d) => d.headline.overstated?.[1] ?? 0));
  const rows = datasets.map((d) => [
    { node: h("span", { class: "rule" }, h("a", { class: "rule__name", href: resultsLink(d), text: d.title }),
      h("span", { class: "rule__what", text: KIND_TAG[d.kind] ?? d.kind })) },
    d.headline.shuffle ? chanceText(d.headline.shuffle.chance) : "n/a",
    stageCell(d.headline.shuffle), stageCell(d.headline.person), clipCell(d),
    overstatedCell(d.headline.overstated, widest),
  ]);
  return [
    h("div", { class: "table-wrap" },
      dataTable("Accuracy at each exam rule, as the range across models. Guessing is the share of the most common label, for the shuffled exam.",
        ["Recording", "Guessing", "Shuffle every slice", "New person", "New person, new clips",
          { text: "Shuffle overstates by", class: "col-delta" }], rows)),
    noiseNote(datasets),
  ].filter(Boolean);
}

/** "At guessing" is a point comparison with no error bar; the signal-free control shows what that hides. */
function noiseNote(datasets) {
  const control = unflaggedNull(datasets);
  if (!control) return null;
  const stage = control.headline.person;
  return aside(`"At guessing" compares one number with another and has no error bar. `
    + `"${control.title}" has no signal planted, and on a new person it still scores ${spanText(stage)} `
    + `against guessing at ${stage.chance.toFixed(2)}, so it is not flagged. A margin that small is what noise looks like here.`);
}

export function initStudy(report) {
  clear(document.getElementById("study-published")).append(...publishedTable(report));
  clear(document.getElementById("study-models")).append(...models(report));
  clear(document.getElementById("study-ladder")).append(ladderTable(report));
  clear(document.getElementById("study-data")).append(...dataTableFor(report).filter(Boolean));
  clear(document.getElementById("study-results")).append(...resultsTable(report));
}
