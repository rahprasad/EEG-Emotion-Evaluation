// Test status, read from the junit file pytest wrote at export time.

import { h } from "../lib/dom.js";
import { statusBadge } from "./shared.js";

function testRow(test) {
  const kind = test.outcome === "passed" ? "good" : test.outcome === "failed" ? "critical" : "pending";
  return h("li", { class: "test" }, statusBadge(kind, test.outcome),
    h("span", {}, h("span", { class: "test__name", text: test.name }), test.about ? h("span", { class: "test__about", text: test.about }) : null));
}

function suiteNode(suite, open) {
  const failed = suite.tests.filter((t) => t.outcome === "failed").length;
  return h("details", { class: "suite", open },
    h("summary", {},
      h("span", {}, h("span", { class: "suite__file", text: suite.file }), suite.about ? h("span", { class: "suite__about", text: suite.about }) : null),
      statusBadge(failed ? "critical" : "good", failed ? `${failed} failed` : `${suite.tests.length} passed`)),
    h("ul", { class: "suite__tests" }, suite.tests.map(testRow)));
}

export function initTests(report) {
  const body = document.getElementById("tests-body");
  if (!report.tests) {
    body.append(h("p", { class: "card__sub", text: "Test results were not exported. Run scripts/export_ui.py without --skip-tests." }));
    return;
  }
  const { totals, suites } = report.tests;
  const total = totals.passed + totals.failed + totals.skipped;
  body.append(
    h("div", { class: "tests__summary" },
      h("span", { class: "tests__count", text: `${totals.passed} of ${total}` }),
      statusBadge(totals.failed ? "critical" : "good", totals.failed ? `${totals.failed} failing` : "all passing"),
      h("span", { class: "card__sub", text: `pytest, run when the data was exported on ${report.generated}` })),
    ...suites.map((suite, i) => suiteNode(suite, i === 0 || suite.tests.some((t) => t.outcome === "failed"))));
}
