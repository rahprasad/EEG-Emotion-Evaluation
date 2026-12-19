// "The split is the experiment": pick a protocol, see which trials it trains
// and tests on, and what the test set had already seen.

import { clear, h } from "../lib/dom.js";
import { blockGrid, leakFractions, statusCounts } from "../lib/splits.js";
import { pick, writeParam } from "../lib/state.js";
import { meterList } from "./shared.js";

const CLIP_NAMES = "ABCDEFGHIJKL";
const AUTO_MS = 1400;

function gridNode(splits, status) {
  const rows = blockGrid(splits, status);
  const grid = h("div", { class: "split-grid", role: "img",
    "aria-label": "Grid of people by clips. Each square holds one tick per trial, marked train, test or unused.",
    style: { "grid-template-columns": `auto repeat(${splits.n_stimuli}, minmax(0, 1fr))` } });
  grid.append(h("div"));
  for (let clip = 0; clip < splits.n_stimuli; clip += 1) {
    const label = rows[0][clip].label;
    grid.append(h("div", { class: "split-grid__head" }, h("b", { text: `clip ${CLIP_NAMES[clip]}` }), splits.class_names[label].replace("_", " ")));
  }
  rows.forEach((row, subject) => {
    grid.append(h("div", { class: "split-grid__row", text: `person ${subject + 1}` }));
    for (const cell of row) {
      grid.append(h("div", { class: "block" }, [...cell.ticks].map((c) => h("span", { class: `tick tick--${c}` }))));
    }
  });
  return grid;
}

function leakMeters(splits, status, hasStimulusGuard) {
  const leak = leakFractions(splits.trials, status);
  return meterList([
    { label: "Test blocks also in train", value: leak.blocks },
    { label: "Test people also in train", value: leak.subjects },
    { label: "Test clips also in train", value: leak.stimuli, informational: !hasStimulusGuard },
  ]);
}

function factsNode(info) {
  const fact = (term, text) => h("div", { class: "fact" }, h("p", { class: "fact__term", text: term }), h("p", { text }));
  return h("div", { class: "facts" }, fact("Held out", info.held_out), fact("It answers", info.answers), fact("Guard", info.guard));
}

export function initProtocols(report) {
  const list = document.getElementById("protocol-list");
  const stage = document.getElementById("protocol-stage");
  const order = report.protocol_order;
  const splits = report.splits;
  const state = { protocol: pick(new URLSearchParams(window.location.search), "protocol", order, "naive_trial"), fold: 0, timer: null };

  // The stepper is built once and stays in the DOM. Re-creating its buttons
  // on every fold dropped keyboard focus to <body>, on each click and on each
  // tick of the auto cycle.
  const foldLabel = h("span", { class: "stepper__label", "aria-live": "polite" });
  const autoButton = h("button", { class: "icon-btn", type: "button", "aria-pressed": "false", text: "Cycle folds",
    onclick: () => setAuto(!state.timer) });
  const step = (delta) => {
    const count = splits.protocols[state.protocol].length;
    state.fold = (state.fold + delta + count) % count;
    renderFold();
  };
  const stepperNode = h("div", { class: "stepper" },
    h("button", { class: "icon-btn", type: "button", "aria-label": "Previous fold", text: "←", onclick: () => { setAuto(false); step(-1); } }),
    h("button", { class: "icon-btn", type: "button", "aria-label": "Next fold", text: "→", onclick: () => { setAuto(false); step(1); } }),
    autoButton, foldLabel);
  const foldBody = h("div", { class: "stage__body" });
  const factsSlot = h("div");
  stage.append(h("div", { class: "stage card" }, stepperNode, foldBody, factsSlot));

  function setAuto(on) {
    if (state.timer) window.clearInterval(state.timer);
    state.timer = on ? window.setInterval(() => step(1), AUTO_MS) : null;
    autoButton.textContent = on ? "Pause" : "Cycle folds";
    autoButton.setAttribute("aria-pressed", String(on));
    // a screen reader should hear a fold the user stepped to, not every auto tick
    foldLabel.setAttribute("aria-live", on ? "off" : "polite");
  }

  function renderFold() {
    const folds = splits.protocols[state.protocol];
    const { id, status } = folds[state.fold];
    const counts = statusCounts(status);
    clear(foldLabel).append(`Fold ${state.fold + 1} of ${folds.length} `, h("code", { text: id }));
    const legend = h("div", { class: "legend" },
      h("span", { class: "legend__item" }, h("span", { class: "swatch swatch--train" }), `train, ${counts.train} trials`),
      h("span", { class: "legend__item" }, h("span", { class: "swatch swatch--test" }), `test, ${counts.test} trials`),
      counts.unused ? h("span", { class: "legend__item" }, h("span", { class: "swatch swatch--unused" }), `used by neither, ${counts.unused}`) : null);
    clear(foldBody).append(legend,
      h("div", { class: "stage__grid-wrap" }, gridNode(splits, status)),
      leakMeters(splits, status, state.protocol === "loso_stimulus"));
  }

  function select(protocol) {
    setAuto(false);
    state.protocol = protocol;
    state.fold = 0;
    writeParam("protocol", protocol);
    for (const tab of list.children) {
      const on = tab.dataset.protocol === protocol;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
    }
    clear(factsSlot).append(factsNode(report.protocols[protocol]));
    stage.setAttribute("aria-labelledby", `tab-${protocol}`);
    renderFold();
  }

  order.forEach((protocol, i) => {
    const info = report.protocols[protocol];
    list.append(h("button", { class: "protocol-tab", type: "button", role: "tab", id: `tab-${protocol}`,
      "data-protocol": protocol, "aria-controls": "protocol-stage", onclick: () => select(protocol) },
      h("span", { class: "protocol-tab__step", text: String(i + 1).padStart(2, "0") }),
      h("span", { class: "protocol-tab__label", text: info.label }),
      h("span", { class: "protocol-tab__id", text: protocol })));
  });
  list.addEventListener("keydown", (event) => {
    const delta = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!delta) return;
    event.preventDefault();
    const next = order[(order.indexOf(state.protocol) + delta + order.length) % order.length];
    select(next);
    document.getElementById(`tab-${next}`).focus();
  });
  select(state.protocol);
}

