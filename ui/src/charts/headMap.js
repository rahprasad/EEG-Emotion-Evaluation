// Canvas scalp map: a smoothed field clipped to the head, the head outline,
// and one dot per electrode filled with that electrode's exact value.

import { DIVERGING_LUT, divergingCss, divergingIndex } from "../lib/color.js";
import { kernelWeights, nearestChannel, smoothField } from "../lib/topomap.js";

const GRID = 96;
const ASPECT = 560 / 520;
const LABELLED = new Set(["C3", "Cz", "C4", "Fpz", "Oz"]);

function cssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function paintField(image, field, inside, limit) {
  const px = image.data;
  for (let cell = 0; cell < field.length; cell += 1) {
    const lut = divergingIndex(field[cell] / limit);
    px[cell * 4] = DIVERGING_LUT[lut];
    px[cell * 4 + 1] = DIVERGING_LUT[lut + 1];
    px[cell * 4 + 2] = DIVERGING_LUT[lut + 2];
    px[cell * 4 + 3] = inside[cell] ? 255 : 0;
  }
}

function drawOutline(ctx, { cx, cy, radius, dpr }, ink, surface) {
  ctx.lineWidth = 1.5 * dpr;
  ctx.strokeStyle = ink;
  ctx.fillStyle = surface;
  for (const side of [-1, 1]) {                       // ears, half hidden behind the head
    ctx.beginPath();
    ctx.ellipse(cx + side * radius * 1.01, cy, radius * 0.07, radius * 0.17, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  const spread = 0.17;
  ctx.beginPath();                                     // nose
  ctx.moveTo(cx - Math.sin(spread) * radius, cy - Math.cos(spread) * radius);
  ctx.lineTo(cx, cy - radius * 1.13);
  ctx.lineTo(cx + Math.sin(spread) * radius, cy - Math.cos(spread) * radius);
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.fill();
}

function drawElectrodes(ctx, geometry, channels, values, limit, highlight, ink) {
  const { cx, cy, radius, dpr } = geometry;
  ctx.font = `600 ${11 * dpr}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  channels.forEach((channel, i) => {
    const x = cx + channel.x * radius;
    const y = cy - channel.y * radius;
    const active = i === highlight;
    ctx.beginPath();
    ctx.arc(x, y, (active ? 6 : 3.4) * dpr, 0, Math.PI * 2);
    ctx.fillStyle = divergingCss(values[i] / limit);
    ctx.fill();
    ctx.lineWidth = (active ? 2 : 0.9) * dpr;
    ctx.strokeStyle = ink;
    ctx.stroke();
    if (LABELLED.has(channel.name) || active) {
      ctx.fillStyle = ink;
      ctx.fillText(channel.name, x, y - 8 * dpr);
    }
  });
}

export function createHeadMap(canvas, channels) {
  const model = kernelWeights(channels, GRID);
  const field = new Float32Array(GRID * GRID);
  const offscreen = document.createElement("canvas");
  offscreen.width = GRID;
  offscreen.height = GRID;
  const offCtx = offscreen.getContext("2d");
  const image = offCtx.createImageData(GRID, GRID);
  const ctx = canvas.getContext("2d");
  const ink = cssVar("--ink", "#16181d");
  const surface = cssVar("--surface", "#fffdf8");
  let geometry = null;
  let last = null;

  function measure() {
    const width = canvas.clientWidth || 520;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(width * ASPECT * dpr);
    geometry = { dpr, cx: canvas.width / 2, cy: canvas.height * 0.54, radius: canvas.width * 0.42 };
  }

  function draw(values, limit, highlight = -1) {
    if (!geometry) measure();
    last = { values, limit, highlight };
    const { cx, cy, radius } = geometry;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawOutline(ctx, geometry, ink, surface);
    paintField(image, smoothField(model, values, field), model.inside, limit);
    offCtx.putImageData(image, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(offscreen, cx - radius, cy - radius, radius * 2, radius * 2);
    ctx.restore();
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.lineWidth = 1.5 * geometry.dpr;
    ctx.strokeStyle = ink;
    ctx.stroke();
    drawElectrodes(ctx, geometry, channels, values, limit, highlight, ink);
  }

  return {
    draw,
    resize() {
      measure();
      if (last) draw(last.values, last.limit, last.highlight);
    },
    /** Electrode under a pointer position given in client coordinates, or -1. */
    pick(clientX, clientY) {
      if (!geometry) return -1;
      const box = canvas.getBoundingClientRect();
      const scale = canvas.width / box.width;
      const x = ((clientX - box.left) * scale - geometry.cx) / geometry.radius;
      const y = -((clientY - box.top) * scale - geometry.cy) / geometry.radius;
      return nearestChannel(channels, x, y, 0.1);
    },
  };
}
