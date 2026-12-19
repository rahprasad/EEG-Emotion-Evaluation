"""Scalp maps and a stream replay for the report UI.

Everything here is in sensor space: one value per electrode. EEG does not
resolve neurons, or even brain areas without a head model and source
localisation. An electrode sums the synchronous activity of a very large
number of cells, blurred by skull and scalp, so a map from this module shows
where on the scalp a quantity was large, not which cells fired. The UI says
so next to the map.
"""
from __future__ import annotations

import numpy as np

from .data import EEGDataset
from .models import BANDS, BandPowerLogReg, band_log_power, make_model
from .stream import StreamSimulator, trials_to_stream

OUTER_RADIUS = 0.94     # where the outermost electrode lands inside the unit head circle
MAP_BANDS = {"alpha": "mu / alpha, 8 to 13 Hz", "beta": "beta, 13 to 30 Hz"}


def electrode_layout(ch_names: list[str], montage: str = "standard_1005") -> list[dict]:
    """Top-down electrode positions: nose up, right ear right, vertex at the origin.

    Azimuthal equidistant projection of the template montage about Cz, then
    scaled so the outermost electrode sits just inside the unit circle the UI
    draws as the head. It is a schematic: distances from the vertex are in
    proportion, the outline is not anatomy. Channels the montage does not
    know are returned without x / y.
    """
    import mne

    known = mne.channels.make_standard_montage(montage).get_positions()["ch_pos"]
    lookup = {name.lower(): np.asarray(p, dtype=float) for name, p in known.items()}
    pos = {n: lookup[n.lower()] for n in ch_names if n.lower() in lookup}
    if len(pos) < 4:
        return [dict(name=n) for n in ch_names]

    pts = np.stack(list(pos.values()))
    # least-squares sphere through the electrodes: |p|^2 = 2 p.c + (r^2 - |c|^2)
    A = np.c_[2 * pts, np.ones(len(pts))]
    centre = np.linalg.lstsq(A, (pts ** 2).sum(axis=1), rcond=None)[0][:3]
    pole = lookup["cz"] - centre if "cz" in lookup else np.array([0.0, 0.0, 1.0])
    pole /= np.linalg.norm(pole)
    front = np.array([0.0, 1.0, 0.0])
    front = front - front.dot(pole) * pole
    front /= np.linalg.norm(front)
    right = np.cross(front, pole)

    flat = {}
    for name, p in pos.items():
        u = p - centre
        u /= np.linalg.norm(u)
        angle = np.arccos(np.clip(u.dot(pole), -1.0, 1.0))
        direction = np.array([u.dot(right), u.dot(front)])
        norm = np.linalg.norm(direction)
        flat[name] = direction / norm * angle if norm > 1e-9 else np.zeros(2)
    scale = OUTER_RADIUS / max(max(np.linalg.norm(v) for v in flat.values()), 1e-9)
    return [dict(name=n, x=round(float(flat[n][0] * scale), 4), y=round(float(flat[n][1] * scale), 4))
            if n in flat else dict(name=n) for n in ch_names]


def channel_band_power(X: np.ndarray, sfreq: float, band: str) -> np.ndarray:
    """(trials, channels, samples) -> (trials, channels) log power in one band."""
    return band_log_power(X, sfreq, {band: BANDS[band]})


def class_contrast(ds: EEGDataset, band: str, positive: int = 1, negative: int = 0) -> dict:
    """Per electrode: log band power for class ``positive`` minus class ``negative``.

    The difference is taken inside each subject and then averaged across
    subjects, so a person's overall signal level cancels. ``t`` is the
    one-sample t statistic of those per-subject differences against zero,
    uncorrected for the number of electrodes.
    """
    power = channel_band_power(ds.X, ds.sfreq, band)
    subj = ds.meta["subject"].to_numpy()
    diffs = []
    for s in ds.subjects:
        pos = power[(subj == s) & (ds.y == positive)]
        neg = power[(subj == s) & (ds.y == negative)]
        if len(pos) and len(neg):
            diffs.append(pos.mean(axis=0) - neg.mean(axis=0))
    if not diffs:
        raise ValueError("class contrast needs at least one subject with trials of both classes")
    diffs = np.stack(diffs)
    mean = diffs.mean(axis=0)
    sem = diffs.std(axis=0, ddof=1) / np.sqrt(len(diffs)) if len(diffs) > 1 else np.full_like(mean, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(sem > 0, mean / sem, 0.0)
    return dict(
        n_subjects=int(len(diffs)),
        percent=[round(float(v), 3) for v in 100.0 * np.expm1(mean)],
        t=[round(float(v), 2) for v in t],
    )


def decoder_pattern(ds: EEGDataset, positive: int = 1) -> dict[str, list[float]]:
    """What the band-power decoder responds to, per electrode and band.

    Fits the evaluated band-power model on every trial and converts its
    weights to an activation pattern, ``cov(features, output) / var(output)``
    (Haufe et al., NeuroImage 2014). Raw weights are not plotted because a
    weight can be large on an electrode that carries no class signal at all,
    only noise the model is cancelling. Positive means more power there
    pushes the decision toward class ``positive``. One model fit on all
    subjects at once: a description of the decoder, not a held-out result.
    """
    model = BandPowerLogReg(sfreq=ds.sfreq).fit(ds.X, ds.y)
    scaler, logreg = model.clf_[0], model.clf_[-1]
    feats = scaler.transform(band_log_power(ds.X, ds.sfreq, BANDS))
    w = logreg.coef_[0] if len(logreg.classes_) == 2 else logreg.coef_[list(logreg.classes_).index(positive)]
    if len(logreg.classes_) == 2 and logreg.classes_[1] != positive:
        w = -w
    out = feats @ w
    pattern = (feats - feats.mean(axis=0)).T @ (out - out.mean()) / (len(out) * out.var())
    by_band = pattern.reshape(len(BANDS), ds.n_channels)
    return {band: [round(float(v), 4) for v in by_band[i]] for i, band in enumerate(BANDS)}


def replay(ds: EEGDataset, holdout: int, model_name: str = "riemann", window_s: float = 2.0,
           hop_s: float = 0.5, band: str = "alpha") -> dict:
    """Stream one held-out subject through a decoder trained on everyone else.

    Returns one frame per decode window: the decoder's output next to a
    scalp map of band power in that window. The map value is log power with
    two things removed: the electrode's own average over the stream, and the
    whole-scalp average in that window. Whole-scalp power swings together
    from window to window and would paint every frame one colour; what is
    left is where power was unusually high or low relative to the rest of
    the head. Units are standard deviations times 10, clipped at 30.
    ``predicted_share`` and ``truth_share`` give the fraction of windows per
    class, predicted and true, so a one-sided decoder is visible in the export.
    Latency is wall-clock on whatever machine ran the export.
    """
    subj = ds.meta["subject"].to_numpy()
    if holdout not in ds.subjects:
        raise ValueError(f"subject {holdout} is not in the dataset")
    tr, te = np.where(subj != holdout)[0], np.where(subj == holdout)[0]
    model = make_model(model_name, ds.sfreq).fit(ds.X[tr], ds.y[tr])
    eeg, labels = trials_to_stream(ds.X[te], ds.y[te], ds.meta.loc[te, "order"].to_numpy())

    sim = StreamSimulator(model, sfreq=ds.sfreq, window_s=window_s, hop_s=hop_s)
    res = sim.run(eeg, labels)
    ends = np.arange(sim.win, eeg.shape[1] + 1, sim.hop)
    windows = np.stack([eeg[:, e - sim.win:e] for e in ends])
    purity = np.array([np.mean(labels[e - sim.win:e] == truth) for e, truth in zip(ends, res.truths)])
    proba = model.predict_proba(windows)
    p_last = proba[:, -1]

    power = channel_band_power(windows, ds.sfreq, band)
    local = power - power.mean(axis=0)
    local = local - local.mean(axis=1, keepdims=True)
    z = local / (local.std() + 1e-12)
    correct = res.preds == res.truths
    pure = purity >= 0.999
    p50, p95 = np.percentile(res.latencies_ms, [50, 95])
    k = len(ds.class_names)

    def share(labels_: np.ndarray) -> list[float]:
        return [round(float(v), 4) for v in np.bincount(labels_, minlength=k) / len(labels_)]

    return dict(
        subject=int(holdout), model=model_name, n_train_subjects=int(len(ds.subjects) - 1),
        n_train_trials=int(len(tr)), window_s=window_s, hop_s=hop_s, band=band,
        class_names=ds.class_names, accuracy=round(float(correct.mean()), 4),
        # windows whose samples all carry one label; neighbouring trials of the
        # same class can share such a window, so this is not "one trial"
        accuracy_one_class_windows=round(float(correct[pure].mean()), 4) if pure.any() else None,
        n_one_class_windows=int(pure.sum()),
        # frames carry p = P(this class). With more than two classes it is one
        # class's probability, not a confidence.
        p_class=ds.class_names[-1],
        # A decoder that answers one class every time scores that class's share
        # of the stream. Both shares are exported so the page can say so.
        predicted_share=share(res.preds), truth_share=share(res.truths),
        latency_ms=dict(p50=round(float(p50), 2), p95=round(float(p95), 2)),
        frames=[dict(t=round(float(t), 2), truth=int(tv), pred=int(pv), p=round(float(pp), 3),
                     ms=round(float(ms), 2), pure=bool(pu),
                     z=[int(v) for v in np.clip(np.round(zr * 10), -30, 30)])
                for t, tv, pv, pp, ms, pu, zr in zip(res.times_s, res.truths, res.preds, p_last,
                                                    res.latencies_ms, pure, z)],
    )


def build_topo(ds: EEGDataset, holdout: int, model_name: str = "riemann",
               holdout_preselected: bool = False) -> dict:
    """Everything the scalp section of the UI needs for one dataset.

    ``holdout_preselected`` is the caller's statement that the replay subject
    was fixed before any replay result existed. The page repeats that claim
    only when this is true.
    """
    a, b = ds.class_names[1], ds.class_names[0]
    maps = []
    for band, label in MAP_BANDS.items():
        c = class_contrast(ds, band)
        maps.append(dict(id=f"contrast_{band}", kind="data", band=label,
                         label=f"{a} minus {b}", unit="% power", values=c["percent"], t=c["t"],
                         n_subjects=c["n_subjects"]))
    pattern = decoder_pattern(ds)
    for band, label in MAP_BANDS.items():
        maps.append(dict(id=f"pattern_{band}", kind="decoder", band=label,
                         label="what the band-power decoder responds to", unit="pattern (a.u.)",
                         values=pattern[band], t=None, n_subjects=int(len(ds.subjects))))
    return dict(
        dataset=ds.name, n_subjects=int(len(ds.subjects)), n_trials=ds.n_trials,
        sfreq=ds.sfreq, class_names=ds.class_names,
        channels=electrode_layout(ds.ch_names), maps=maps,
        replay=dict(replay(ds, holdout, model_name), preselected=bool(holdout_preselected)),
    )
