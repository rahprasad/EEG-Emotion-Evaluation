import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { kernelWeights, nearestChannel, smoothField, symmetricLimit } from "../src/lib/topomap.js";

const channels = [{ name: "L", x: -0.5, y: 0 }, { name: "R", x: 0.5, y: 0 }, { name: "F", x: 0, y: 0.7 }];

test("kernel weights sum to one inside the head and are zero outside", () => {
  const model = kernelWeights(channels, 32, 0.2);
  for (let cell = 0; cell < 32 * 32; cell += 1) {
    let total = 0;
    for (let k = 0; k < 3; k += 1) total += model.weights[cell * 3 + k];
    if (model.inside[cell]) assert.ok(Math.abs(total - 1) < 1e-5);
    else assert.equal(total, 0);
  }
  assert.equal(model.inside[0], 0, "corner is outside the circle");
  assert.equal(model.inside[16 * 32 + 16], 1, "centre is inside");
});

test("a constant input gives a constant field, so smoothing invents no structure", () => {
  const model = kernelWeights(channels, 24);
  const field = smoothField(model, [3, 3, 3]);
  field.forEach((v, cell) => assert.ok(Math.abs(v - (model.inside[cell] ? 3 : 0)) < 1e-5));
});

test("the field stays between the smallest and largest electrode value", () => {
  const model = kernelWeights(channels, 24);
  const field = smoothField(model, [-2, 5, 1]);
  field.forEach((v, cell) => { if (model.inside[cell]) assert.ok(v >= -2 - 1e-5 && v <= 5 + 1e-5); });
});

test("the field is negative near a negative electrode and positive near a positive one", () => {
  const size = 40;
  const model = kernelWeights(channels, size, 0.15);
  const field = smoothField(model, [-1, 1, 0]);
  const at = (x, y) => field[Math.floor(((1 - y) / 2) * size) * size + Math.floor(((x + 1) / 2) * size)];
  assert.ok(at(-0.5, 0) < -0.5);
  assert.ok(at(0.5, 0) > 0.5);
});

test("symmetricLimit rounds the peak up to a round number", () => {
  assert.equal(symmetricLimit([-2.9, 4.78]), 5);
  assert.equal(symmetricLimit([0.158, -0.05]), 0.2);
  assert.equal(symmetricLimit([-30, 12]), 50);
  assert.equal(symmetricLimit([10, -3]), 10);
  assert.equal(symmetricLimit([0, 0]), 1);
});

test("nearestChannel finds the closest electrode within reach", () => {
  assert.equal(nearestChannel(channels, 0.48, 0.03), 1);
  assert.equal(nearestChannel(channels, 0, 0), -1);
  assert.equal(nearestChannel(channels, 0, 0, 1), 0);
});

test("the exported PhysioNet layout puts C3 on the left and every electrode inside the head", () => {
  const topo = JSON.parse(readFileSync(new URL("../data/topo.json", import.meta.url)));
  const byName = Object.fromEntries(topo.channels.map((c) => [c.name, c]));
  assert.equal(topo.channels.length, 64);
  assert.ok(byName.C3.x < 0 && byName.C4.x > 0 && byName.Fpz.y > 0 && byName.Oz.y < 0);
  topo.channels.forEach((c) => assert.ok(Math.hypot(c.x, c.y) <= 1));
  topo.maps.forEach((m) => assert.equal(m.values.length, 64));
  topo.replay.frames.forEach((f) => assert.equal(f.z.length, 64));
});
