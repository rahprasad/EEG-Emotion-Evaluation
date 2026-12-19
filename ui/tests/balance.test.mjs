import assert from "node:assert/strict";
import { test } from "node:test";

import { classesUnequal, noSkill } from "../src/lib/balance.js";

test("no skill is one over the number of classes", () => {
  assert.equal(noSkill(2), 0.5);
  assert.ok(Math.abs(noSkill(3) - 1 / 3) < 1e-12);
});

test("a 65/35 split is unequal, a 50.4/49.6 split is not", () => {
  assert.equal(classesUnequal({ n_classes: 2, chance: 0.65 }), true);
  assert.equal(classesUnequal({ n_classes: 2, chance: 0.5043 }), false);
});

test("three classes are judged against one third, not one half", () => {
  assert.equal(classesUnequal({ n_classes: 3, chance: 0.417 }), true);
  assert.equal(classesUnequal({ n_classes: 3, chance: 0.3333 }), false);
});

test("a dataset with no class counts is never called unequal", () => {
  assert.equal(classesUnequal({ n_classes: null, chance: 0.9 }), false);
  assert.equal(classesUnequal({ n_classes: 2, chance: null }), false);
});
