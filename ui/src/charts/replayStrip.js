// Timeline under the replay: what was imagined, what the decoder said, and
// the decoder's probability, with a playhead. One canvas, three lanes.

const LANES = { truth: [0, 14], pred: [18, 32], prob: [42, 92] };
export const STRIP_HEIGHT = 92;

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function createReplayStrip(canvas, frames) {
  const ctx = canvas.getContext("2d");
  const colors = { classes: [cssVar("--class-a"), cssVar("--class-b")], ink: cssVar("--ink"),
                   axis: cssVar("--axis"), muted: cssVar("--ink-3") };
  let dpr = 1;
  let current = 0;

  function measure() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round((canvas.clientWidth || 600) * dpr);
    canvas.height = Math.round(STRIP_HEIGHT * dpr);
  }

  function lane(key, [top, bottom]) {
    const step = canvas.width / frames.length;
    frames.forEach((frame, i) => {
      ctx.fillStyle = colors.classes[frame[key]];
      ctx.fillRect(i * step, top * dpr, Math.max(1, step - (step > 3 ? 1 : 0)), (bottom - top) * dpr);
    });
  }

  function probability([top, bottom]) {
    const step = canvas.width / frames.length;
    const y = (p) => (bottom - p * (bottom - top)) * dpr;
    ctx.strokeStyle = colors.axis;
    ctx.lineWidth = dpr;
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    ctx.beginPath();
    ctx.moveTo(0, y(0.5));
    ctx.lineTo(canvas.width, y(0.5));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = 2 * dpr;
    ctx.lineJoin = "round";
    ctx.beginPath();
    frames.forEach((frame, i) => ctx[i ? "lineTo" : "moveTo"]((i + 0.5) * step, y(frame.p)));
    ctx.stroke();
  }

  function draw(frame = current) {
    current = frame;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    lane("truth", LANES.truth);
    lane("pred", LANES.pred);
    probability(LANES.prob);
    const x = ((frame + 0.5) * canvas.width) / frames.length;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, canvas.height);
    ctx.stroke();
  }

  return {
    draw,
    resize() { measure(); draw(); },
    /** Frame index under a pointer position given in client coordinates. */
    frameAt(clientX) {
      const box = canvas.getBoundingClientRect();
      const ratio = (clientX - box.left) / box.width;
      return Math.min(frames.length - 1, Math.max(0, Math.floor(ratio * frames.length)));
    },
  };
}
