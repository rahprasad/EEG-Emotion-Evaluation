import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { blockGrid, leakFractions, statusCounts } from "../src/lib/splits.js";

const report = JSON.parse(readFileSync(new URL("../data/report.json", import.meta.url)));
const splits = report.splits;
const fold = (name, i = 0) => splits.protocols[name][i].status;

test("statusCounts adds up to the number of trials", () => {
  const counts = statusCounts(fold("loso_stimulus"));
  assert.equal(counts.train + counts.test + counts.unused, splits.trials.length);
  assert.ok(counts.unused > 0);
  assert.equal(statusCounts(fold("naive_trial")).unused, 0);
});

test("blockGrid has one cell per person and clip, with every trial placed once", () => {
  const rows = blockGrid(splits, fold("loso"));
  assert.equal(rows.length, splits.n_subjects);
  rows.forEach((row) => {
    assert.equal(row.length, splits.n_stimuli);
    row.forEach((cell) => assert.equal(cell.ticks.length, splits.trials_per_block));
  });
  const testRows = rows.filter((row) => row.every((cell) => /^e+$/.test(cell.ticks)));
  assert.equal(testRows.length, 1, "LOSO tests exactly one whole person");
});

test("leak fractions in the diagram match what each protocol promises", () => {
  const expected = {
    block_kfold: { blocks: 0, subjects: 1 },
    within_subject: { blocks: 0, subjects: 1 },
    loso: { blocks: 0, subjects: 0, stimuli: 1 },
    loso_stimulus_seen: { blocks: 0, subjects: 0, stimuli: 1 },
    loso_stimulus: { blocks: 0, subjects: 0, stimuli: 0 },
  };
  for (const [name, want] of Object.entries(expected)) {
    splits.protocols[name].forEach(({ id, status }) => {
      const got = leakFractions(splits.trials, status);
      for (const [key, value] of Object.entries(want)) assert.equal(got[key], value, `${name}/${id}/${key}`);
    });
  }
  splits.protocols.naive_trial.forEach(({ status }) => {
    const got = leakFractions(splits.trials, status);
    assert.equal(got.subjects, 1);
    assert.ok(got.blocks > 0.8, "nearly every test block is also in train");
  });
});

test("leakFractions returns null when nothing is tested", () => {
  assert.deepEqual(leakFractions(splits.trials, "r".repeat(splits.trials.length)),
    { blocks: null, subjects: null, stimuli: null });
});
