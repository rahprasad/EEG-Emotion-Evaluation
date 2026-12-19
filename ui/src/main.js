import { h } from "./lib/dom.js";
import { createTooltip } from "./lib/tooltip.js";
import { initHeroMap, initHeroStats } from "./sections/hero.js";
import { initProtocols } from "./sections/protocols.js";
import { initResults } from "./sections/results.js";
import { initScalp } from "./sections/scalp.js";
import { runSections } from "./lib/study.js";
import { initStudy } from "./sections/study.js";
import { initTests } from "./sections/tests.js";

async function loadJson(path) {
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

function showError(message) {
  const node = document.getElementById("load-error");
  node.textContent = message;
  node.hidden = false;
}

function scalpUnavailable(reason) {
  const text = `Scalp maps are not exported yet (${reason}). Run: python scripts/export_ui.py --topo`;
  document.getElementById("scalp-body").append(h("p", { class: "pending", text }));
  document.getElementById("hero-caption").textContent = text;
}

async function main() {
  const tooltip = createTooltip(document.getElementById("tooltip"));
  const [report, topo] = await Promise.allSettled([loadJson("data/report.json"), loadJson("data/topo.json")]);

  if (report.status === "rejected") {
    showError(`Could not load the results (${report.reason.message}). Serve this folder over HTTP and run scripts/export_ui.py first.`);
    return;
  }
  document.getElementById("generated").textContent = report.value.generated;
  document.getElementById("generated").dateTime = report.value.generated;
  const sections = [
    ["headline figures", () => initHeroStats(report.value)],
    ["the study", () => initStudy(report.value)],
    ["splits", () => initProtocols(report.value)],
    ["results", () => initResults(report.value, tooltip)],
    ["guards", () => initTests(report.value)],
  ];
  if (topo.status === "fulfilled") {
    sections.push(["the head replay", () => initHeroMap(topo.value)], ["scalp maps", () => initScalp(topo.value, tooltip)]);
  } else {
    scalpUnavailable(topo.reason.message);
  }
  const failed = runSections(sections);
  if (failed.length) {
    showError(`Part of the report failed to render: ${failed.map((f) => `${f.name} (${f.message})`).join("; ")}. Re-run scripts/export_ui.py.`);
  }
}

main().catch((error) => showError(`The report failed to render: ${error.message}`));
