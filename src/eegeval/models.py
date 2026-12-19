"""Features and models.

Three models share one interface (``fit(X, y)`` / ``predict(X)`` on raw
trials) so the evaluation loop doesn't care which it's holding.

  * ``BandPowerLogReg``: log band power (differential entropy) per channel and
    band, then standardize + logistic regression. The standard classical
    pipeline in the SEED / DEAP literature.

  * ``RiemannianLogReg``: trial covariance matrices, tangent-space mapping,
    logistic regression. Usually the strongest non-deep baseline in EEG.

  * ``EEGNetClassifier``: thin wrapper over braindecode's EEGNet. Optional
    dependency; imports lazily so the classical models run without torch.

The two classical models split the work into ``trial_features`` (per trial,
nothing fitted) and ``fit_features`` / ``predict_features`` (everything that
is fitted), so the evaluation loop can compute the per-trial step once per run
and still fit every fitted step on the training fold alone.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def band_log_power(X: np.ndarray, sfreq: float, bands: dict = BANDS) -> np.ndarray:
    """(trials, ch, samples) -> (trials, ch * n_bands) log variance per band.

    For a Gaussian signal, log-variance is differential entropy up to a
    constant, so this is the 'DE feature' used throughout the EEG affect
    literature.
    """
    feats = []
    nyq = sfreq / 2.0
    for lo, hi in bands.values():
        hi = min(hi, nyq * 0.95)
        if lo >= hi:
            continue
        sos = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
        Xf = sosfiltfilt(sos, X, axis=-1)
        feats.append(np.log(np.var(Xf, axis=-1) + 1e-10))
    return np.concatenate(feats, axis=1)


class _FeatureModel(BaseEstimator, ClassifierMixin):
    """Per-trial features, then a fitted pipeline. Subclasses give ``trial_features`` and ``_pipeline``."""

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _pipeline(self) -> Pipeline:
        raise NotImplementedError

    def fit_features(self, F: np.ndarray, y: np.ndarray):
        self.clf_ = self._pipeline().fit(F, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_features(self, F: np.ndarray) -> np.ndarray:
        return self.clf_.predict(F)

    def fit(self, X: np.ndarray, y: np.ndarray):
        return self.fit_features(self.trial_features(X), y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_features(self.trial_features(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict_proba(self.trial_features(X))


class BandPowerLogReg(_FeatureModel):
    """``bands`` defaults to the five canonical bands. Pass a subset when the
    data has been band-pass filtered narrower than that (PhysioNet is
    filtered 4-40 Hz here, so delta is filter residue)."""

    def __init__(self, sfreq: float = 128.0, C: float = 1.0, bands: dict | None = None):
        self.sfreq = sfreq
        self.C = C
        self.bands = bands

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """Uses nothing but the trial itself, so it can be computed once for a
        whole dataset and indexed per fold."""
        return band_log_power(X, self.sfreq, self.bands or BANDS)

    def _pipeline(self) -> Pipeline:
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))


class RiemannianLogReg(_FeatureModel):
    def __init__(self, C: float = 1.0, estimator: str = "oas"):
        self.C = C
        self.estimator = estimator

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """One covariance matrix per trial. The estimator shrinks each trial's
        covariance using that trial alone, so this too is safe to compute once."""
        from pyriemann.estimation import Covariances

        return Covariances(estimator=self.estimator).transform(X.astype(np.float64))

    def _pipeline(self) -> Pipeline:
        from pyriemann.tangentspace import TangentSpace

        # the tangent-space reference point, the scaler and the classifier are all fitted on training folds only
        return make_pipeline(
            TangentSpace(metric="riemann"), StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))


PREDICT_BATCH = 256


def build_eegnet(n_chans: int, n_outputs: int, n_times: int):
    from braindecode.models import EEGNet

    return EEGNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times)


class EEGNetClassifier(BaseEstimator, ClassifierMixin):
    """braindecode EEGNet. Requires ``pip install -e .[deep]``."""

    def __init__(self, n_epochs: int = 30, lr: float = 1e-3, batch_size: int = 64,
                 device: str | None = None, seed: int = 0):
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray, validation: tuple[np.ndarray, np.ndarray] | None = None):
        """Train from scratch. ``history_`` gets one row per pass: mean training
        loss and wall-clock seconds. ``validation=(X, y)`` adds accuracy on that
        set after each pass. It is only scored, never trained or normalised on,
        so passing it does not change the fitted model."""
        import torch

        from .device import default_device, place

        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        self.model_ = build_eegnet(X.shape[1], len(self.classes_), X.shape[2])

        # per-channel standardization, fit on train only
        self.mu_ = X.mean(axis=(0, 2), keepdims=True)
        self.sd_ = X.std(axis=(0, 2), keepdims=True) + 1e-8
        Xn = torch.tensor((X - self.mu_) / self.sd_, dtype=torch.float32)
        # the device has to reproduce the CPU on real batches before it is used (see device.py)
        # every batch size this fit will use, plus the two prediction uses (a full chunk, a single trial)
        sizes = {self.batch_size, len(Xn) % self.batch_size, PREDICT_BATCH, 1} - {0}
        probes = [Xn[:size] for size in sorted(sizes)]
        dev = self.device_ = place(self.model_, probes, self.device or default_device())
        # whole training set lives on the device; per-batch host->device copies dominated the step time
        Xn = Xn.to(dev)
        yt = torch.tensor(np.searchsorted(self.classes_, y), dtype=torch.long, device=dev)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()

        n = len(Xn)
        g = torch.Generator().manual_seed(self.seed)
        self.history_ = []
        for epoch in range(1, self.n_epochs + 1):
            self.model_.train()
            start, total = time.perf_counter(), 0.0
            perm = torch.randperm(n, generator=g).to(dev)
            for i in range(0, n, self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(Xn[b]), yt[b])
                loss.backward()
                opt.step()
                total += loss.item() * len(b)       # .item() also waits for the device, so the timing is honest
            row = dict(epoch=epoch, loss=total / n, seconds=time.perf_counter() - start)
            if validation is not None:
                row["val_acc"] = float(np.mean(self.predict(validation[0]) == validation[1]))
            self.history_.append(row)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        Xn = torch.tensor((X - self.mu_) / self.sd_, dtype=torch.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(Xn), PREDICT_BATCH):
                logits = self.model_(Xn[i:i + PREDICT_BATCH].to(self.device_))
                out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def make_model(name: str, sfreq: float, **kw) -> BaseEstimator:
    if name == "bandpower":
        return BandPowerLogReg(sfreq=sfreq, **kw)
    if name == "riemann":
        return RiemannianLogReg(**kw)
    if name == "eegnet":
        return EEGNetClassifier(**kw)
    raise ValueError(f"unknown model '{name}'")
