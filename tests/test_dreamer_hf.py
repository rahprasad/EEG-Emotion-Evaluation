"""The Monash MONSTER copy of DREAMER (Hugging Face ``monster-monash/DREAMERV`` and ``DREAMERA``).

Every test builds a small copy in the same file layout: one array of
overlapping 2 s windows in subject then clip order, one label file per
target, and a metadata file that is a pickled dict holding ``subject_id``.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pytest
from helpers import assert_every_protocol_runs, assert_matched_pair

from eegeval.dreamer_hf import STRIDE, WINDOW, WINDOWS_PER_CLIP, load_dreamer_hf, read_subject_ids

SFREQ = 128.0
N_CH = 14
LAYOUT = [9, 12, 10, 14, 9, 11, 13, 10, 9, 12, 15, 9, 10, 11, 9, 13, 12, 10]     # windows per clip, 18 clips
SMALL = dict(layout=LAYOUT, tail_seconds=4.0, window_seconds=2.0, step_seconds=2.0, l_freq=None, h_freq=None)


def clip_labels(n_subjects, seed):
    """Per person and clip, a high/low label for each target. Differs between people."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (2, len(LAYOUT)))
    noise = rng.normal(0, 1, (2, n_subjects, len(LAYOUT)))
    return ((base[:, None, :] + noise) > 0).astype(np.int64)                      # (target, subject, clip)


def write_copy(root, n_subjects=6, seed=0, layout=LAYOUT, stride=STRIDE, edit=None):
    """Write the four files. ``edit(X, yv, ya, ids)`` may change the arrays before saving."""
    rng = np.random.default_rng(seed)
    labels = clip_labels(n_subjects, seed)
    X, yv, ya, ids = [], [], [], []
    for s in range(n_subjects):
        for c, n_win in enumerate(layout):
            length = (n_win - 1) * stride + WINDOW
            # a ramp marks the position inside the clip, an offset marks the clip
            sig = (rng.normal(0, 1.0, (N_CH, length)) + 100.0 * c + np.arange(length) / SFREQ).astype(np.float32)
            for w in range(n_win):
                X.append(sig[:, w * stride:w * stride + WINDOW])
                yv.append(labels[0, s, c])
                ya.append(labels[1, s, c])
                ids.append(s + 1)
    X, yv, ya, ids = np.stack(X), np.asarray(yv), np.asarray(ya), np.asarray(ids, dtype=np.int8)
    if edit is not None:
        X, yv, ya, ids = edit(X, yv, ya, ids)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "DREAMERV_X.npy", X)
    np.save(root / "DREAMERV_y.npy", yv)
    np.save(root / "DREAMERA_y.npy", ya)
    np.save(root / "DREAMERV_metadata.npy", {"subject_id": ids}, allow_pickle=True)
    return root


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    return write_copy(tmp_path_factory.mktemp("dreamer_hf"))


def test_the_expected_layout_is_dreamers_eighteen_clips():
    assert len(WINDOWS_PER_CLIP) == 18
    assert sum(WINDOWS_PER_CLIP) == 7402
    seconds = [((n - 1) * STRIDE + WINDOW) / SFREQ for n in WINDOWS_PER_CLIP]
    assert min(seconds) == 67.0 and max(seconds) == 394.0


def test_design_is_read_from_the_files(copy):
    ds = load_dreamer_hf(copy, **SMALL)
    assert ds.subjects.tolist() == [1, 2, 3, 4, 5, 6]
    assert ds.n_channels == N_CH and ds.sfreq == SFREQ
    assert ds.n_samples == int(2.0 * SFREQ)
    assert sorted(ds.meta["stimulus"].unique().tolist()) == list(range(18))
    assert ds.name == "dreamer_hf_valence"
    assert ds.class_names == ["low_valence", "high_valence"]


def test_every_clip_gives_the_same_number_of_trials(copy):
    ds = load_dreamer_hf(copy, **SMALL)
    per_clip = ds.meta.groupby(["subject", "stimulus"]).size()
    assert per_clip.nunique() == 1 and per_clip.iloc[0] == 2
    assert len(per_clip) == 6 * 18


def test_no_two_trials_share_a_sample(copy):
    """The copy's windows overlap by 75%. The loader must not pass that overlap on."""
    ds = load_dreamer_hf(copy, **SMALL)
    ramp = ds.X[:, 0, :] - 100.0 * ds.meta["stimulus"].to_numpy()[:, None]       # seconds into the clip, plus noise
    first = ds.meta.groupby(["subject", "stimulus"]).head(1).index
    second = ds.meta.groupby(["subject", "stimulus"]).tail(1).index
    gap = ramp[second].mean(axis=1) - ramp[first].mean(axis=1)
    assert np.allclose(gap, 2.0, atol=0.5)                                       # one full window apart


def test_trials_come_from_the_end_of_the_clip(copy):
    """Clip 10 has 15 windows, so it is (15 - 1) * 0.5 + 2 = 9 s long; a 4 s tail starts at 5 s."""
    ds = load_dreamer_hf(copy, **SMALL)
    rows = ds.meta[(ds.meta["subject"] == 1) & (ds.meta["stimulus"] == 10)].index
    start = (ds.X[rows, 0, :] - 1000.0).mean(axis=1)                             # mean time of each trial
    assert np.allclose(start, [6.0, 8.0], atol=0.3)


def test_rebuilt_clip_matches_the_signal_the_windows_were_cut_from(tmp_path):
    kept = {}

    def remember(X, yv, ya, ids):
        kept["X"] = X.copy()
        return X, yv, ya, ids

    write_copy(tmp_path, n_subjects=2, edit=remember)
    ds = load_dreamer_hf(tmp_path, layout=LAYOUT, tail_seconds=6.0, window_seconds=6.0, step_seconds=6.0,
                         l_freq=None, h_freq=None)
    # clip 0 has 9 windows = exactly 6 s: windows 0, 4 and 8 tile it
    expected = np.concatenate([kept["X"][0], kept["X"][4], kept["X"][8]], axis=-1)
    assert np.array_equal(ds.X[0], expected)


def test_labels_are_per_person_not_per_clip(copy):
    ds = load_dreamer_hf(copy, **SMALL)
    per_clip = ds.meta.assign(y=ds.y).groupby("stimulus")["y"].nunique()
    assert (per_clip == 2).sum() >= 6
    assert ds.meta.assign(y=ds.y).groupby(["subject", "stimulus"])["y"].nunique().max() == 1


def test_arousal_uses_its_own_label_file(copy):
    valence = load_dreamer_hf(copy, target="valence", **SMALL)
    arousal = load_dreamer_hf(copy, target="arousal", **SMALL)
    assert arousal.name == "dreamer_hf_arousal"
    assert np.array_equal(valence.X, arousal.X)
    assert not np.array_equal(valence.y, arousal.y)
    with pytest.raises(ValueError, match="valence or arousal"):
        load_dreamer_hf(copy, target="dominance", **SMALL)


def test_label_note_states_what_this_copy_cannot_tell_you(copy):
    note = load_dreamer_hf(copy, **SMALL).label_note
    for phrase in ("Monash", "as shipped", "not re-derived", "ratings are not in this copy", "presentation order"):
        assert phrase in note, phrase


def test_subject_filter(copy):
    assert load_dreamer_hf(copy, subjects=[2, 5], **SMALL).subjects.tolist() == [2, 5]
    with pytest.raises(ValueError, match="not in this copy"):
        load_dreamer_hf(copy, subjects=[40], **SMALL)


def test_missing_files_say_where_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="monster-monash/DREAMERV"):
        load_dreamer_hf(tmp_path)


def test_a_copy_with_a_different_clip_layout_is_refused(tmp_path):
    """Clips in another order have boundaries in other places. Either check may catch it first."""
    shifted = LAYOUT[1:] + LAYOUT[:1]
    write_copy(tmp_path, layout=shifted)
    with pytest.raises(ValueError, match="label changes inside clip|do not overlap"):
        load_dreamer_hf(tmp_path, **SMALL)


def test_a_label_that_changes_inside_a_clip_is_refused(tmp_path):
    def flip(X, yv, ya, ids):
        ya = ya.copy()
        ya[LAYOUT[0] + 4] = 1 - ya[LAYOUT[0] + 4]
        return X, yv, ya, ids

    write_copy(tmp_path, edit=flip)
    with pytest.raises(ValueError, match="subject 1: the arousal label changes inside clip 1"):
        load_dreamer_hf(tmp_path, **SMALL)


def test_a_copy_with_the_wrong_number_of_windows_is_refused(tmp_path):
    write_copy(tmp_path, edit=lambda X, yv, ya, ids: (X[:-3], yv[:-3], ya[:-3], ids[:-3]))
    with pytest.raises(ValueError, match="windows for subject"):
        load_dreamer_hf(tmp_path, **SMALL)


def test_windows_that_do_not_overlap_as_expected_are_refused(tmp_path):
    """The clip is rebuilt on the assumption of a 64-sample stride. If that is wrong, say so."""
    def scramble(X, yv, ya, ids):
        X = X.copy()
        X[5] += 0.25
        return X, yv, ya, ids

    write_copy(tmp_path, edit=scramble)
    with pytest.raises(ValueError, match="do not overlap"):
        load_dreamer_hf(tmp_path, **SMALL)


def test_a_clip_shorter_than_the_tail_is_refused(copy):
    with pytest.raises(ValueError, match="shorter than tail_seconds"):
        load_dreamer_hf(copy, **{**SMALL, "tail_seconds": 7.0})


def test_subject_ids_are_read_without_unpickling(copy):
    with pytest.raises(ValueError):
        np.load(copy / "DREAMERV_metadata.npy", allow_pickle=False)              # it is a pickle
    ids = read_subject_ids(copy / "DREAMERV_metadata.npy")
    assert ids.dtype == np.int8 and len(ids) == 6 * sum(LAYOUT)
    assert np.unique(ids).tolist() == [1, 2, 3, 4, 5, 6]


def test_a_hostile_metadata_file_is_not_executed(tmp_path):
    marker = tmp_path / "executed"

    class Hostile:
        def __reduce__(self):
            return (os.mkdir, (str(marker),))

    path = tmp_path / "DREAMERV_metadata.npy"
    header = b"{'descr': '|O', 'fortran_order': False, 'shape': (), }".ljust(117) + b"\n"
    payload = pickle.dumps(Hostile(), protocol=3)
    path.write_bytes(b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + payload)
    with pytest.raises(ValueError, match="subject_id"):
        read_subject_ids(path)
    assert not marker.exists()


@pytest.mark.parametrize("target", ["valence", "arousal"])
def test_every_protocol_passes_the_guards(copy, target):
    assert_every_protocol_runs(load_dreamer_hf(copy, target=target, **SMALL))


def test_stimulus_pair_is_matched(copy):
    assert_matched_pair(load_dreamer_hf(copy, **SMALL), n_folds=6 * 3, clips_per_fold=6)
