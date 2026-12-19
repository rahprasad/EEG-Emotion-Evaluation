// Pieces used by more than one section.

import { h } from "../lib/dom.js";
import { percent } from "../lib/format.js";

/** Short dataset-kind labels for chips and table cells. */
export const KIND_TAG = { real: "real", real_copy: "real, copy", synthetic: "synthetic", simulated: "simulated" };

/** Icon plus label, so a status never rests on colour alone. */
export function statusBadge(kind, label) {
  const icon = { good: "✓", critical: "!", pending: "…" }[kind];
  return h("span", { class: `status status--${kind}` }, h("span", { class: "status__icon", "aria-hidden": "true", text: icon }), label);
}

/**
 * Rows of { label, value in [0, 1] or null, informational }.
 * A non-zero share is a leak unless the row is informational, meaning the
 * protocol does not promise to keep that thing out of train.
 */
export function meterList(rows) {
  return h("div", { class: "meters" }, rows.map((row) => {
    if (row.value === null || row.value === undefined) {
      return h("div", { class: "meter" }, h("span", { class: "meter__label", text: row.label }),
        h("span", { class: "meter__track" }), h("span", { class: "meter__value meter__na", text: "n/a" }), h("span"));
    }
    const badge = row.value === 0 ? statusBadge("good", "clean")
      : row.informational ? statusBadge("pending", "not guarded") : statusBadge("critical", "leaks");
    return h("div", { class: "meter" },
      h("span", { class: "meter__label", text: row.label }),
      h("span", { class: "meter__track" }, h("span", { class: "meter__fill", style: { transform: `scaleX(${row.value})` } })),
      h("span", { class: "meter__value", text: percent(row.value) }),
      badge);
  }));
}

/** A collapsible table view: the accessible twin of a chart. */
export function tableView(summary, table) {
  return h("details", { class: "table-view" }, h("summary", { text: summary }), h("div", { class: "table-wrap" }, table));
}

export function dataTable(caption, head, rows) {
  return h("table", { class: "data" },
    h("caption", { text: caption }),
    h("thead", {}, h("tr", {}, head.map((cell) => h("th", { scope: "col", class: cell.class, text: cell.text ?? cell })))),
    h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell, i) =>
      h(i === 0 ? "th" : "td", { scope: i === 0 ? "row" : null, class: cell?.class }, cell?.node ?? cell?.text ?? cell))))));
}
