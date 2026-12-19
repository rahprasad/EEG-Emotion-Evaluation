"""Measure what training the neural network costs, whether the device can be
trusted, and whether training has converged.

The accuracy tables cannot answer these on their own:

* ``training_cost``: how long is one pass over the data on each device, how
  long does one prediction take, and does the device reproduce the CPU?
* ``learning_curve``: after how many passes does accuracy on people the
  network has never seen stop improving? A model at chance after 30 passes is
  broken, underfit, or has nothing to learn, and only the curve tells which.

Neither tunes anything. The curve holds out whole people, is run once, and
its output is a diagnostic, not a number in the results tables.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .data import EEGDataset
from .device import available_devices, device_gap
from .models import PREDICT_BATCH, EEGNetClassifier, build_eegnet


def training_cost(X: np.ndarray, y: np.ndarray, devices: list[str] | None = None, n_epochs: int = 3,
                  batch_size: int = 64) -> list[dict]:
    """Per device: seconds per pass, trials per second, single-trial prediction time, and whether the
    device computes what the CPU computes.

    ``raw_gap`` is the largest output difference from the CPU for EEGNet as braindecode builds it,
    ``gap`` the same for the model as trained here (after ``device.place``). The first pass is dropped
    from the timing when there is more than one: it pays for kernel compilation and memory allocation.
    """
    rows = []
    for device in devices or available_devices():
        model = EEGNetClassifier(n_epochs=n_epochs, batch_size=batch_size, device=device).fit(X, y)
        Xn = torch.tensor((X[:PREDICT_BATCH] - model.mu_) / model.sd_, dtype=torch.float32)
        probes = [Xn[:batch_size], Xn]
        seconds = float(np.median([row["seconds"] for row in model.history_[1:] or model.history_]))
        model.predict(X[:1])                                  # warm-up
        start = time.perf_counter()
        for trial in X[:50]:
            model.predict(trial[None])
        rows.append(dict(
            device=device, trained_on=model.device_, n_trials=len(X), batch_size=batch_size,
            seconds_per_epoch=seconds, trials_per_second=len(X) / seconds,
            predict_ms_per_trial=(time.perf_counter() - start) * 1000 / min(50, len(X)),
            raw_gap=device_gap(build_eegnet(X.shape[1], len(model.classes_), X.shape[2]), probes, device),
            gap=device_gap(model.model_, probes, model.device_)))
    return rows


def learning_curve(ds: EEGDataset, n_epochs: int = 100, held_out_fraction: float = 0.2, seed: int = 0,
                   device: str | None = None) -> dict:
    """Train once on most people and score the rest after every pass."""
    subjects = np.random.default_rng(seed).permutation(ds.subjects)
    held = np.sort(subjects[:max(1, round(len(subjects) * held_out_fraction))])
    is_held = ds.meta["subject"].isin(held).to_numpy()
    model = EEGNetClassifier(n_epochs=n_epochs, seed=seed, device=device)
    model.fit(ds.X[~is_held], ds.y[~is_held], validation=(ds.X[is_held], ds.y[is_held]))
    return dict(
        dataset=ds.name, device=model.device_, held_out_subjects=[int(s) for s in held],
        n_train=int((~is_held).sum()), n_held_out=int(is_held.sum()),
        chance=float(np.bincount(ds.y[is_held]).max() / is_held.sum()),
        history=model.history_)
