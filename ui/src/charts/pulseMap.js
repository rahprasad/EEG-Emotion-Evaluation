// The hero head: electrodes on a dark field that glow with their own value and
// send out a ring when they move past a threshold. Same data and the same
// smoothing as the analysis maps; only the drawing differs.

import { ringAt } from "../lib/pulse.js";
import { kernelWeights, smoothField } from "../lib/topomap.js";

const GRID = 72;
const ASPECT = 1.02;
const FIELD_ALPHA = 215;          // of 255, at the top of the scale
const RING_REACH = 0.16;          // how far a ring travels, in head radii

function cssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

/** "#rrggbb" to [r, g, b]. Anything else (a named colour, oklch()) gives the fallback. */
function hexToRgb(hex, fallback) {
  const value = /^#[0-9a-f]{6}$/i.test(hex) ? hex : fallback;
  const n = parseInt(value.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

const rgba = ([r, g, b], alpha) => `rgba(${r}, ${g}, ${b}, ${alpha})`;

function drawHead(ctx, { cx, cy, radius, dpr }, line) {
  ctx.lineWidth = 1.25 * dpr;
  ctx.strokeStyle = rgba(line, 0.55);
  const spread = 0.16;
  ctx.beginPath();                                     // nose
  ctx.moveTo(cx - Math.sin(spread) * radius, cy - Math.cos(spread) * radius);
  ctx.lineTo(cx, cy - radius * 1.12);
  ctx.lineTo(cx + Math.sin(spread) * radius, cy - Math.cos(spread) * radius);
  ctx.stroke();
  for (const side of [-1, 1]) {                        // ears
    ctx.beginPath();
    ctx.ellipse(cx + side * radius * 1.035, cy, radius * 0.055, radius * 0.16, 0, -Math.PI / 2, Math.PI / 2, side < 0);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = rgba(line, 0.09);                  // faint guides, like a scope
  ctx.lineWidth = dpr;
  ctx.beginPath();
  ctx.arc(cx, cy, radius * 0.5, 0, Math.PI * 2);
  ctx.moveTo(cx - radius, cy);
  ctx.lineTo(cx + radius, cy);
  ctx.moveTo(cx, cy - radius);
  ctx.lineTo(cx, cy + radius);
  ctx.stroke();
}

export function createPulseMap(canvas, channels) {
  const model = kernelWeights(channels, GRID, 0.15);
  const field = new Float32Array(GRID * GRID);
  const offscreen = document.createElement("canvas");
  offscreen.width = GRID;
  offscreen.height = GRID;
  const offCtx = offscreen.getContext("2d");
  const image = offCtx.createImageData(GRID, GRID);
  const ctx = canvas.getContext("2d");
  const cool = hexToRgb(cssVar("--pulse-cool", "#5aa9ff"), "#5aa9ff");
  const warm = hexToRgb(cssVar("--pulse-warm", "#ff7a5c"), "#ff7a5c");
  const line = hexToRgb(cssVar("--night-ink", "#e9edf6"), "#e9edf6");
  let geometry = null;
  let last = null;

  function measure() {
    const width = canvas.clientWidth || 520;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(width * ASPECT * dpr);
    geometry = { dpr, cx: canvas.width / 2, cy: canvas.height * 0.54, radius: canvas.width * 0.4 };
  }

  function paintField(values, limit) {
    smoothField(model, values, field);
    const px = image.data;
    for (let cell = 0; cell < field.length; cell += 1) {
      const t = Math.max(-1, Math.min(1, field[cell] / limit));
      const colour = t < 0 ? cool : warm;
      px[cell * 4] = colour[0];
      px[cell * 4 + 1] = colour[1];
      px[cell * 4 + 2] = colour[2];
      px[cell * 4 + 3] = model.inside[cell] ? Math.abs(t) ** 1.3 * FIELD_ALPHA : 0;   // the usual level stays dark
    }
    offCtx.putImageData(image, 0, 0);
  }

  /** `rings` are { electrode, born, sign }; `now` is on the same clock as `born`. */
  function draw(values, limit, rings = [], now = 0, ringLifeMs = 1) {
    if (!geometry) measure();
    last = { values, limit };
    const { cx, cy, radius, dpr } = geometry;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    paintField(values, limit);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(offscreen, cx - radius, cy - radius, radius * 2, radius * 2);
    ctx.restore();

    drawHead(ctx, geometry, line);

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    channels.forEach((channel, i) => {
      const x = cx + channel.x * radius;
      const y = cy - channel.y * radius;
      const strength = Math.min(1, Math.abs(values[i]) / limit);
      const colour = values[i] < 0 ? cool : warm;
      ctx.shadowColor = rgba(colour, 0.9);
      ctx.shadowBlur = 16 * strength * dpr;
      ctx.beginPath();
      ctx.arc(x, y, (1.6 + 3.2 * strength) * dpr, 0, Math.PI * 2);
      ctx.fillStyle = strength < 0.12 ? rgba(line, 0.42) : rgba(colour, 0.35 + 0.65 * strength);
      ctx.fill();
    });
    ctx.shadowBlur = 0;
    for (const ring of rings) {
      const state = ringAt(now - ring.born, ringLifeMs);
      if (!state) continue;
      const channel = channels[ring.electrode];
      ctx.beginPath();
      ctx.arc(cx + channel.x * radius, cy - channel.y * radius, (5 * dpr) + state.scale * radius * RING_REACH, 0, Math.PI * 2);
      ctx.lineWidth = 1.5 * dpr;
      ctx.strokeStyle = rgba(ring.sign < 0 ? cool : warm, 0.85 * state.alpha);
      ctx.stroke();
    }
    ctx.restore();
  }

  return {
    draw,
    resize() {
      measure();
      if (last) draw(last.values, last.limit);
    },
  };
}
