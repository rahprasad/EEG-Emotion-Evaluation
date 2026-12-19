import json

import numpy as np
import pandas as pd
import pytest

from eegeval.data import EEGDataset, load_synthetic
from eegeval.topo import build_topo, channel_band_power, class_contrast, decoder_pattern, electrode_layout, replay


def test_layout_is_a_top_down_head():
    names = ["Fpz", "Cz", "C3", "C4", "Oz", "T7", "T8", "T9", "T10", "Iz", "NOPE"]
    pos = {c["name"]: c for c in electrode_layout(names)}
    assert pos["Cz"]["x"] == pytest.approx(0, abs=0.02) and pos["Cz"]["y"] == pytest.approx(0, abs=0.02)
    assert pos["C3"]["x"] < -0.25 and pos["C4"]["x"] > 0.25          # left hemisphere on the left
    assert pos["Fpz"]["y"] > 0.5 and pos["Oz"]["y"] < -0.5           # nose up
    assert abs(pos["C3"]["x"] + pos["C4"]["x"]) < 0.05               # symmetric
    radius = {n: np.hypot(c["x"], c["y"]) for n, c in pos.items() if "x" in c}
    assert radius["C3"] < radius["T7"] < radius["T9"]
    assert max(radius.values()) == pytest.approx(0.94, abs=1e-3)     # everything inside the head circle
    assert "x" not in pos["NOPE"]


def _two_class(n_subjects=4, per_class=12, n_ch=3, sfreq=64.0, boost_ch=1, boost=2.0, seed=0):
    """Class 1 has ``boost`` times the 10 Hz amplitude on one channel."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sfreq * 2)) / sfreq
    X, y, rows = [], [], []
    for s in range(n_subjects):
        gain = rng.uniform(0.5, 5.0)                     # subjects differ a lot in overall level
        for i in range(2 * per_class):
            label = i % 2
            x = rng.normal(size=(n_ch, len(t))) * 0.3
            amp = np.ones(n_ch)
            amp[boost_ch] = boost if label else 1.0
            x += amp[:, None] * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28))
            X.append((gain * x).astype(np.float32))
            y.append(label)
            rows.append(dict(subject=s, session=0, block=i // 6, order=len(rows)))
    return EEGDataset(X=np.stack(X), y=np.asarray(y), meta=pd.DataFrame(rows), sfreq=sfreq,
                      ch_names=["C3", "Cz", "C4"], class_names=["rest", "task"], name="toy")


def test_band_power_shape():
    d = _two_class()
    assert channel_band_power(d.X, d.sfreq, "alpha").shape == (d.n_trials, 3)


def test_class_contrast_finds_the_planted_channel_despite_subject_gain():
    c = class_contrast(_two_class(), "alpha")
    assert c["n_subjects"] == 4
    assert int(np.argmax(c["percent"])) == 1
    assert c["percent"][1] > 150                          # amplitude x2 is power x4, diluted by noise
    assert abs(c["percent"][0]) < 20 and abs(c["percent"][2]) < 20
    assert c["t"][1] > 5


def test_decoder_pattern_points_at_the_planted_channel_and_band():
    p = decoder_pattern(_two_class())
    assert set(p) == {"delta", "theta", "alpha", "beta", "gamma"}
    alpha = np.abs(p["alpha"])
    assert int(np.argmax(alpha)) == 1 and p["alpha"][1] > 0
    assert alpha[1] > 3 * max(np.abs(p["gamma"]))


def test_replay_frames_match_the_simulator():
    d = load_synthetic(n_subjects=4, trials_per_block=4, n_channels=6, seed=1)
    r = replay(d, holdout=2, model_name="bandpower", window_s=2.0, hop_s=1.0)
    n_samples = int((d.meta["subject"] == 2).sum()) * d.n_samples
    assert len(r["frames"]) == (n_samples - 256) // 128 + 1
    assert r["n_train_subjects"] == 3 and r["subject"] == 2
    acc = np.mean([f["pred"] == f["truth"] for f in r["frames"]])
    assert r["accuracy"] == pytest.approx(acc, abs=1e-4)
    for f in r["frames"]:
        assert len(f["z"]) == 6 and max(map(abs, f["z"])) <= 30 and 0.0 <= f["p"] <= 1.0
    # windows are one trial long and hop half a trial, so every other window is a single trial
    assert r["n_one_class_windows"] == sum(f["pure"] for f in r["frames"]) > 0
    assert r["p_class"] == r["class_names"][-1]
    with pytest.raises(ValueError, match="not in the dataset"):
        replay(d, holdout=99)


def test_replay_reports_how_one_sided_the_decoder_was():
    """Regression seed from the 109-subject export: on subject 7 the decoder
    answered one class in every window, and its 51% accuracy was only the
    share of that class in the stream. The export has to say so."""
    d = load_synthetic(n_subjects=4, trials_per_block=4, n_channels=6, seed=1)
    r = replay(d, holdout=2, model_name="bandpower", window_s=2.0, hop_s=1.0)
    preds = np.array([f["pred"] for f in r["frames"]])
    truths = np.array([f["truth"] for f in r["frames"]])
    n_classes = len(r["class_names"])
    assert r["predicted_share"] == pytest.approx(np.bincount(preds, minlength=n_classes) / len(preds), abs=1e-4)
    assert r["truth_share"] == pytest.approx(np.bincount(truths, minlength=n_classes) / len(truths), abs=1e-4)
    assert sum(r["predicted_share"]) == pytest.approx(1.0, abs=1e-3)


def test_build_topo_is_valid_json():
    d = _two_class()
    out = build_topo(d, holdout=0, model_name="bandpower")
    json.dumps(out, allow_nan=False)
    assert [m["id"] for m in out["maps"]] == ["contrast_alpha", "contrast_beta", "pattern_alpha", "pattern_beta"]
    assert out["maps"][0]["label"] == "task minus rest"
    assert len(out["channels"]) == 3 and len(out["maps"][0]["values"]) == 3
    # the page may only say "picked in advance" when the exporter says so
    assert out["replay"]["preselected"] is False
    assert build_topo(d, holdout=0, model_name="bandpower", holdout_preselected=True)["replay"]["preselected"] is True


def test_class_contrast_needs_a_subject_with_both_classes():
    d = _two_class()
    one_class = d.subset(np.where(d.y == 0)[0])
    with pytest.raises(ValueError, match="both classes"):
        class_contrast(one_class, "alpha")
