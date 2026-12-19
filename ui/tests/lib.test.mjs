import assert from "node:assert/strict";
import { test } from "node:test";

import { divergingRgb, divergingIndex } from "../src/lib/color.js";
import { accuracy, clock, integer, percent, points, signed } from "../src/lib/format.js";
import { advance } from "../src/lib/player.js";
import { hashUnit, linear, paddedExtent, ticks } from "../src/lib/scale.js";
import { pick } from "../src/lib/state.js";

test("format: accuracy, points, percent, signed, integer, clock", () => {
  assert.equal(accuracy(0.5976), "0.598");
  assert.equal(accuracy(null), "n/a");
  assert.equal(points(0.2318), "+23.2 pts");
  assert.equal(points(-0.0079), "−0.8 pts");
  assert.equal(points(0.0001), "0.0 pts", "a rounded zero carries no sign");
  assert.equal(points(null), "n/a");
  assert.equal(percent(0.5), "50%");
  assert.equal(signed(-2.34), "−2.3");
  assert.equal(signed(4.415), "+4.4");
  assert.equal(integer(4918), "4,918");
  assert.equal(clock(93.5), "1:33");
});

test("scale: linear maps the domain ends to the range ends", () => {
  const y = linear([0.4, 0.8], [200, 0]);
  assert.equal(y(0.4), 200);
  assert.equal(y(0.8), 0);
  assert.ok(Math.abs(y(0.6) - 100) < 1e-9);
});

test("scale: ticks are round and inside the extent", () => {
  assert.deepEqual(ticks(0.4, 0.9, 5), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);
  assert.deepEqual(ticks(0, 1, 2), [0, 0.5, 1]);
  assert.deepEqual(ticks(3, 3), [3]);
});

test("scale: paddedExtent rounds outward", () => {
  assert.deepEqual(paddedExtent([0.502, 0.626]), [0.45, 0.65]);
  assert.deepEqual(paddedExtent([0.333, 0.838]), [0.3, 0.9]);
});

test("scale: jitter is deterministic and in range", () => {
  const a = hashUnit(7, 2);
  assert.equal(a, hashUnit(7, 2));
  assert.ok(a >= 0 && a < 1);
  assert.notEqual(a, hashUnit(8, 2));
});

test("color: neutral at zero, blue below, red above, clamped outside", () => {
  assert.deepEqual(divergingRgb(0), [239, 239, 239]);
  const [nr, , nb] = divergingRgb(-1);
  const [pr, , pb] = divergingRgb(1);
  assert.ok(nb > nr, "negative end is blue");
  assert.ok(pr > pb, "positive end is red");
  assert.deepEqual(divergingRgb(-5), divergingRgb(-1));
  assert.deepEqual(divergingRgb(NaN), divergingRgb(0));
  assert.equal(divergingIndex(1) % 3, 0);
});

test("color: lightness falls monotonically away from the midpoint", () => {
  const luma = (t) => { const [r, g, b] = divergingRgb(t); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  for (const sign of [-1, 1]) {
    let previous = luma(0);
    for (let k = 1; k <= 10; k += 1) {
      const now = luma((sign * k) / 10);
      assert.ok(now < previous, `step ${sign * k}`);
      previous = now;
    }
  }
});

test("player: advance steps whole frames, keeps the remainder, wraps", () => {
  assert.deepEqual(advance({ frame: 0, carryMs: 0 }, 100, 8, 10), { frame: 0, carryMs: 100 });
  assert.deepEqual(advance({ frame: 0, carryMs: 100 }, 50, 8, 10), { frame: 1, carryMs: 25 });
  assert.deepEqual(advance({ frame: 9, carryMs: 0 }, 250, 8, 10), { frame: 1, carryMs: 0 });
  // regression: the first animation frame can carry a timestamp earlier than play(),
  // which stepped the playhead to frame -1 and crashed the draw
  assert.deepEqual(advance({ frame: 0, carryMs: 0 }, -4, 8, 10), { frame: 0, carryMs: 0 });
});

test("state: pick only accepts known values", () => {
  const params = new URLSearchParams("data=physionet_mi&map=<script>");
  assert.equal(pick(params, "data", ["synthetic", "physionet_mi"], "synthetic"), "physionet_mi");
  assert.equal(pick(params, "map", ["replay"], "replay"), "replay");
  assert.equal(pick(params, "missing", ["a"], "a"), "a");
});

import { chanceFor, chanceLabelOffset, chanceRuns } from "../src/charts/protocolChart.js";

test("chance is read per protocol and falls back to the dataset rate", () => {
  const dataset = { chance: 0.417, chance_by_protocol: { naive_trial: { chance: 0.417 }, within_subject: { chance: 0.464 } } };
  assert.equal(chanceFor(dataset, "within_subject"), 0.464);
  assert.equal(chanceFor(dataset, "loso"), 0.417);                       // not recorded for this split
  assert.equal(chanceFor({ chance: 0.5, chance_by_protocol: null }, "loso"), 0.5);   // older report
});

test("chance runs merge neighbours with the same rate and split where it changes", () => {
  const dataset = { chance: 0.4, chance_by_protocol: { a: { chance: 0.4 }, b: { chance: 0.4002 }, c: { chance: 0.45 }, d: { chance: 0.4 } } };
  assert.deepEqual(chanceRuns(dataset, ["a", "b", "c", "d"]), [
    { value: 0.4, protocols: ["a", "b"] }, { value: 0.45, protocols: ["c"] }, { value: 0.4, protocols: ["d"] },
  ]);
  assert.deepEqual(chanceRuns(dataset, []), []);
});

test("chance label sits above the line unless a point is in the way", () => {
  assert.equal(chanceLabelOffset(200, []), -6);
  assert.equal(chanceLabelOffset(200, [120, 300]), -6);        // points far away
  assert.equal(chanceLabelOffset(200, [190]), 15);             // point just above the line: label goes below
  assert.equal(chanceLabelOffset(200, [190, 212]), -6);        // both bands taken: stay above
  assert.equal(chanceLabelOffset(200, [210]), -6);             // point only below: stay above
});
