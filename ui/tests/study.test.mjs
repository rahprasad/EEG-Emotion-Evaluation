import assert from "node:assert/strict";
import { test } from "node:test";

import { ladder, runSections, safeLink, spanText, summaryOrder, unflaggedNull } from "../src/lib/study.js";
import { blend, crossings, ringAt } from "../src/lib/pulse.js";

const dataset = {
  id: "demo", title: "Demo", kind: "real_copy", chance: 0.6,
  chance_by_protocol: { naive_trial: 0.6, block_kfold: 0.6, within_subject: 0.58, loso: 0.6, loso_stimulus_seen: 0.6, loso_stimulus: 0.6 },
  protocols: ["naive_trial", "block_kfold", "within_subject", "loso", "loso_stimulus_seen", "loso_stimulus"],
  models: [{ id: "a" }, { id: "b" }],
  accuracy: {
    a: { naive_trial: 0.64, block_kfold: 0.57, within_subject: 0.55, loso: 0.6, loso_stimulus_seen: 0.59, loso_stimulus: 0.586 },
    b: { naive_trial: 0.668, block_kfold: 0.58, within_subject: 0.57, loso: 0.575, loso_stimulus_seen: 0.57, loso_stimulus: 0.556 },
  },
  inflation: { a: 0.04, b: 0.093 },
  leakage: {
    naive_trial: { blocks: 1, subjects: 1, stimuli: 1 }, block_kfold: { blocks: 0, subjects: 1, stimuli: 1 },
    within_subject: { blocks: 0, subjects: 1, stimuli: 0 }, loso: { blocks: 0, subjects: 0, stimuli: 1 },
    loso_stimulus_seen: { blocks: 0, subjects: 0, stimuli: 1 }, loso_stimulus: { blocks: 0, subjects: 0, stimuli: 0 },
  },
};

test("spanText collapses a range that rounds to one value", () => {
  assert.equal(spanText({ lo: 0.64, hi: 0.668 }), "0.64 to 0.67");
  assert.equal(spanText({ lo: 0.601, hi: 0.604 }), "0.60");
  assert.equal(spanText(null), "n/a");
});

test("summaryOrder leads with real emotion recordings and drops pending and secondary runs", () => {
  const list = [
    { id: "syn", kind: "synthetic", status: "run", headline: {} },
    { id: "small", kind: "real", status: "run", secondary: true, headline: {} },
    { id: "ctrl", kind: "real", status: "run", headline: {} },
    { id: "emo2", kind: "real_copy", status: "run", headline: {} },
    { id: "wait", kind: "real", status: "pending" },
    { id: "emo1", kind: "real_copy", status: "run", headline: {} },
  ];
  assert.deepEqual(summaryOrder(list).map((d) => d.id), ["emo2", "emo1", "ctrl", "syn"]);
});

test("ladder reads which shortcuts each rule leaves open from the leakage table", () => {
  const steps = ladder(dataset);
  assert.deepEqual(steps.map((s) => s.protocol), ["naive_trial", "block_kfold", "loso", "loso_stimulus"]);
  assert.deepEqual(steps[0].open, { viewing: true, person: true, clip: true });
  assert.deepEqual(steps[1].open, { viewing: false, person: true, clip: true });
  assert.deepEqual(steps[2].open, { viewing: false, person: false, clip: true });
  assert.deepEqual(steps[3].open, { viewing: false, person: false, clip: false });
});

test("blend interpolates between two frames", () => {
  assert.deepEqual(Array.from(blend([0, 10], [10, 30], 0.25)), [2.5, 15]);
  assert.deepEqual(Array.from(blend([0, 10], [10, 30], 0)), [0, 10]);
});

test("crossings reports electrodes that moved past the threshold, in either direction of sign", () => {
  assert.deepEqual(crossings([0, 21, -5, 19], [25, 22, -20, 10], 20), [0, 2]);
});

test("a ring grows and fades, then expires", () => {
  const early = ringAt(0, 900);
  const late = ringAt(800, 900);
  assert.ok(early.alpha > late.alpha && late.scale > early.scale);
  assert.equal(ringAt(900, 900), null);
  assert.equal(ringAt(-5, 900), null);
});

test("runSections keeps going after one section throws and reports which failed", () => {
  const ran = [];
  const failed = runSections([
    ["first", () => ran.push("first")],
    ["broken", () => { throw new Error("no figures"); }],
    ["last", () => ran.push("last")],
  ]);
  assert.deepEqual(ran, ["first", "last"]);
  assert.deepEqual(failed, [{ name: "broken", message: "no figures" }]);
});

test("safeLink accepts https links only", () => {
  assert.equal(safeLink("https://doi.org/10.1038/x"), "https://doi.org/10.1038/x");
  assert.equal(safeLink("javascript:alert(1)"), null);
  assert.equal(safeLink(undefined), null);
});

test("unflaggedNull finds a signal-free control that the guessing flag did not catch", () => {
  const flagged = { id: "dreamer_sim_arousal", status: "run", headline: { person: { lo: 0.6, hi: 0.64, chance: 0.65, at_guessing: true } } };
  const missed = { id: "dreamer_sim_arousal", status: "run", headline: { person: { lo: 0.657, hi: 0.662, chance: 0.65, at_guessing: false } } };
  assert.equal(unflaggedNull([flagged]), null);
  assert.equal(unflaggedNull([missed]).headline.person.hi, 0.662);
  assert.equal(unflaggedNull([{ id: "other", status: "run", headline: missed.headline }]), null);
});
