"""DREAMER loader, tested against a fixture written in the documented .mat layout.

The real file is access-controlled, so these tests prove the loader matches
the layout it was written against, not that the layout is right.
"""
import numpy as np
import pytest
import scipy.io

from eegeval.data import DREAMER_CHANNELS, load_dreamer

SFREQ = 128
N_SUBJECTS, N_CLIPS = 3, 4
CLIP_SECONDS = [70, 95, 61, 120]            # clips differ in length, as in the real file
VALENCE = np.array([[1, 3, 4, 5], [2, 2, 5, 4], [5, 4, 3, 1]])
AROUSAL = np.array([[4, 4, 2, 1], [3, 5, 1, 2], [2, 2, 4, 4]])


def _subject(rng, s):
    stimuli = np.empty(N_CLIPS, dtype=object)
    baseline = np.empty(N_CLIPS, dtype=object)
    for c, secs in enumerate(CLIP_SECONDS):
        x = rng.normal(size=(secs * SFREQ, 14))
        x[-1, :] = 1000.0 * (s + 1) + c      # marks the true end of each clip
        stimuli[c] = x
        baseline[c] = rng.normal(size=(61 * SFREQ, 14))
    return dict(
        Age="25", Gender="male",
        EEG=dict(baseline=baseline, stimuli=stimuli),
        ScoreValence=VALENCE[s].astype(float), ScoreArousal=AROUSAL[s].astype(float),
        ScoreDominance=np.full(N_CLIPS, 3.0),
    )


@pytest.fixture(scope="module")
def mat_path(tmp_path_factory):
    rng = np.random.default_rng(0)
    data = np.empty(N_SUBJECTS, dtype=object)
    for s in range(N_SUBJECTS):
        data[s] = _subject(rng, s)
    path = tmp_path_factory.mktemp("dreamer") / "DREAMER.mat"
    scipy.io.savemat(path, dict(DREAMER=dict(
        Data=data, EEG_SamplingRate=float(SFREQ),
        EEG_Electrodes=np.array(DREAMER_CHANNELS, dtype=object),
        noOfSubjects=float(N_SUBJECTS), noOfVideoSequences=float(N_CLIPS),
    )))
    return path


def test_shapes_and_metadata(mat_path):
    ds = load_dreamer(mat_path, tail_seconds=60, window_seconds=4, step_seconds=4, l_freq=None, h_freq=None)
    windows_per_clip = 15
    assert ds.X.shape == (N_SUBJECTS * N_CLIPS * windows_per_clip, 14, 4 * SFREQ)
    assert ds.sfreq == SFREQ
    assert ds.ch_names == DREAMER_CHANNELS
    assert ds.name == "dreamer_valence"
    assert sorted(ds.subjects) == [1, 2, 3]
    assert set(ds.meta.columns) >= {"subject", "session", "block", "order", "stimulus", "score"}
    # a clip is one block and one stimulus, and the stimulus id is shared across subjects
    assert (ds.meta["block"] == ds.meta["stimulus"]).all()
    assert sorted(ds.meta["stimulus"].unique()) == list(range(N_CLIPS))
    assert ds.meta["order"].is_monotonic_increasing and ds.meta["order"].is_unique


def test_windows_come_from_the_end_of_each_clip(mat_path):
    ds = load_dreamer(mat_path, tail_seconds=60, window_seconds=4, step_seconds=4, l_freq=None, h_freq=None)
    for s in range(N_SUBJECTS):
        for c in range(N_CLIPS):
            m = ((ds.meta["subject"] == s + 1) & (ds.meta["block"] == c)).to_numpy()
            last_window = ds.X[m][-1]
            assert last_window[0, -1] == pytest.approx(1000.0 * (s + 1) + c)


def test_labels_follow_the_threshold(mat_path):
    ds = load_dreamer(mat_path, target="valence", threshold=3.0, l_freq=None, h_freq=None)
    per_clip = ds.meta.assign(y=ds.y).groupby(["subject", "block"]).agg(y=("y", "first"), n=("y", "nunique"),
                                                                        score=("score", "first"))
    assert (per_clip["n"] == 1).all(), "a clip must carry one label"
    expected = (VALENCE > 3).astype(int).ravel()
    assert per_clip["y"].to_numpy().tolist() == expected.tolist()
    assert per_clip["score"].to_numpy().tolist() == VALENCE.ravel().tolist()
    assert ds.class_names == ["low_valence", "high_valence"]
    assert "3" in ds.label_note and "valence" in ds.label_note


def test_threshold_and_target_change_the_labels(mat_path):
    strict = load_dreamer(mat_path, target="valence", threshold=4.0, l_freq=None, h_freq=None)
    assert strict.y.mean() == pytest.approx((VALENCE > 4).mean())
    arousal = load_dreamer(mat_path, target="arousal", l_freq=None, h_freq=None)
    assert arousal.name == "dreamer_arousal"
    assert arousal.y.mean() == pytest.approx((AROUSAL > 3).mean())


def test_subject_filter_and_bandpass(mat_path):
    raw = load_dreamer(mat_path, subjects=[2], l_freq=None, h_freq=None)
    ds = load_dreamer(mat_path, subjects=[2], l_freq=1.0, h_freq=45.0)
    assert list(ds.subjects) == [2]
    assert ds.X.shape == raw.X.shape and np.isfinite(ds.X).all()
    # white noise loses the power outside 1-45 Hz (Nyquist is 64 Hz); compare
    # the first window of each clip's tail, well away from the end marker
    first = (ds.meta.groupby("block").cumcount() == 0).to_numpy()
    ratio = ds.X[first].var() / raw.X[first].var()
    assert 0.55 < ratio < 0.85


def test_clip_shorter_than_the_tail_is_rejected(mat_path):
    with pytest.raises(ValueError, match="shorter than"):
        load_dreamer(mat_path, tail_seconds=65)


def test_bad_inputs(mat_path, tmp_path):
    with pytest.raises(FileNotFoundError, match="DREAMER"):
        load_dreamer(tmp_path / "missing.mat")
    with pytest.raises(ValueError, match="target"):
        load_dreamer(mat_path, target="happiness")
    with pytest.raises(ValueError, match="no such subjects"):
        load_dreamer(mat_path, subjects=[99])


# --- review findings: bad input must stop the load, not become a label ---

def _rewrite(mat_path, tmp_path, edit):
    raw = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)["DREAMER"]
    subjects = []
    for s, rec in enumerate(np.atleast_1d(raw.Data)):
        d = dict(Age=rec.Age, Gender=rec.Gender,
                 EEG=dict(baseline=rec.EEG.baseline, stimuli=rec.EEG.stimuli),
                 ScoreValence=np.asarray(rec.ScoreValence, dtype=float),
                 ScoreArousal=np.asarray(rec.ScoreArousal, dtype=float),
                 ScoreDominance=np.asarray(rec.ScoreDominance, dtype=float))
        subjects.append(edit(s, d))
    out = tmp_path / "DREAMER_edited.mat"
    data = np.empty(len(subjects), dtype=object)
    data[:] = subjects
    scipy.io.savemat(out, {"DREAMER": dict(Data=data, EEG_SamplingRate=float(SFREQ),
                                           EEG_Electrodes=np.array(DREAMER_CHANNELS, dtype=object))})
    return out


def test_missing_rating_is_an_error_not_a_low_label(mat_path, tmp_path):
    def blank_one(s, d):
        if s == 1:
            d["ScoreValence"] = d["ScoreValence"].copy()
            d["ScoreValence"][2] = np.nan
        return d
    with pytest.raises(ValueError, match="missing .* rating"):
        load_dreamer(_rewrite(mat_path, tmp_path, blank_one), l_freq=None, h_freq=None)


def test_rating_count_must_match_clip_count(mat_path, tmp_path):
    def drop_one(s, d):
        if s == 0:
            d["ScoreValence"] = d["ScoreValence"][:-1]
        return d
    with pytest.raises(ValueError, match="ratings for"):
        load_dreamer(_rewrite(mat_path, tmp_path, drop_one), l_freq=None, h_freq=None)


def test_unknown_subject_in_the_filter_is_an_error(mat_path):
    with pytest.raises(ValueError, match="99"):
        load_dreamer(mat_path, subjects=[1, 99], l_freq=None, h_freq=None)
