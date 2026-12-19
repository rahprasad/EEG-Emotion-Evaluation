// Frame stepping for the replay. `advance` is pure so it can be tested
// without a clock; `createPlayer` drives it from requestAnimationFrame.

/** Move a playhead forward by dtMs at `fps`, wrapping at `count`. */
export function advance(state, dtMs, fps, count) {
  const elapsed = state.carryMs + Math.max(0, dtMs);   // a frame timestamp can precede play()
  const frameMs = 1000 / fps;
  const steps = Math.floor(elapsed / frameMs);
  return { frame: (state.frame + steps) % count, carryMs: elapsed - steps * frameMs };
}

export function createPlayer({ count, fps, onFrame }) {
  let state = { frame: 0, carryMs: 0 };
  let handle = null;
  let last = 0;

  function tick(now) {
    const next = advance(state, Math.min(now - last, 500), fps, count);
    last = now;
    if (next.frame !== state.frame) onFrame(next.frame);
    state = next;
    handle = requestAnimationFrame(tick);
  }

  return {
    get playing() { return handle !== null; },
    get frame() { return state.frame; },
    play() {
      if (handle !== null) return;
      last = performance.now();
      handle = requestAnimationFrame(tick);
    },
    pause() {
      if (handle !== null) cancelAnimationFrame(handle);
      handle = null;
    },
    seek(frame) {
      state = { frame: ((frame % count) + count) % count, carryMs: 0 };
      onFrame(state.frame);
    },
  };
}
