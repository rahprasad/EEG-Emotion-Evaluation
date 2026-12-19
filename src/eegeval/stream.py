"""Real-time decoding simulator.

Replays a held-out subject's EEG as if it were arriving live, runs a
sliding-window decoder, and measures per-window end-to-end latency.
Reports P50 / P95 / max, because P95 is what a user feels and a mean hides it.

The decoder is whatever ``fit`` produced on the OTHER subjects, so this is a
LOSO deployment: the model has never seen this person.

Usage from a script::

    model = make_model("riemann", ds.sfreq).fit(X_train, y_train)
    sim = StreamSimulator(model, sfreq=ds.sfreq, window_s=2.0, hop_s=0.5)
    result = sim.run(continuous_eeg, true_labels_per_sample)
    print(result.summary())
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class StreamResult:
    times_s: np.ndarray            # window end time in stream seconds
    preds: np.ndarray
    truths: np.ndarray
    latencies_ms: np.ndarray       # decode latency per window
    realtime_factor: float         # >1 means we kept up

    @property
    def accuracy(self) -> float:
        return float((self.preds == self.truths).mean())

    def summary(self) -> str:
        p50, p95, mx = np.percentile(self.latencies_ms, [50, 95, 100])
        return (
            f"windows={len(self.preds)}  acc={self.accuracy:.3f}  "
            f"latency p50={p50:.1f}ms p95={p95:.1f}ms max={mx:.1f}ms  "
            f"realtime_factor={self.realtime_factor:.1f}x"
        )


class StreamSimulator:
    def __init__(self, model, sfreq: float, window_s: float = 2.0, hop_s: float = 0.5,
                 realtime: bool = False, warmup: bool = True):
        """
        realtime=True sleeps between hops to emulate wall-clock arrival.
        realtime=False runs as fast as possible and reports how much faster
        than real time the decoder is (the realtime_factor).
        warmup=True runs one untimed predict on the first window first. A
        deployed decoder does this at startup; without it the first call's
        one-off cost (GPU kernel compilation, lazy imports) shows up as the
        max latency and says nothing about steady state.
        """
        self.model = model
        self.sfreq = sfreq
        self.win = int(window_s * sfreq)
        self.hop = int(hop_s * sfreq)
        self.realtime = realtime
        self.warmup = warmup

    def run(self, eeg: np.ndarray, labels: np.ndarray) -> StreamResult:
        """
        eeg    : (channels, samples) continuous stream for one subject
        labels : (samples,) ground-truth label at each sample
        """
        if eeg.shape[1] != len(labels) or eeg.shape[1] < self.win:
            raise ValueError(f"need one label per sample and at least one {self.win}-sample window, "
                             f"got {eeg.shape[1]} samples and {len(labels)} labels")
        n = eeg.shape[1]
        times, preds, truths, lats = [], [], [], []
        if self.warmup:
            self.model.predict(eeg[:, :self.win][None, ...])

        t_start = time.perf_counter()
        for end in range(self.win, n + 1, self.hop):
            if self.realtime:
                target = t_start + (end / self.sfreq)
                now = time.perf_counter()
                if target > now:
                    time.sleep(target - now)
            window = eeg[:, end - self.win:end][None, ...]   # (1, ch, samples)
            t0 = time.perf_counter()
            pred = int(self.model.predict(window)[0])
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append(pred)
            # truth = majority label inside the window
            seg = labels[end - self.win:end]
            truths.append(int(np.bincount(seg).argmax()))
            times.append(end / self.sfreq)
        wall = time.perf_counter() - t_start
        stream_seconds = n / self.sfreq
        return StreamResult(
            times_s=np.asarray(times), preds=np.asarray(preds), truths=np.asarray(truths),
            latencies_ms=np.asarray(lats),
            realtime_factor=stream_seconds / max(wall, 1e-9),
        )


def trials_to_stream(X: np.ndarray, y: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate one subject's trials in acquisition order into a continuous
    stream plus per-sample labels. Good enough for a simulator; real data
    would have inter-trial intervals."""
    idx = np.argsort(order)
    eeg = np.concatenate([X[i] for i in idx], axis=1)
    labels = np.concatenate([np.full(X[i].shape[1], y[i]) for i in idx])
    return eeg, labels
