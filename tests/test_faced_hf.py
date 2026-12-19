"""The braindecode copy of FACED (Hugging Face ``braindecode/faced``).

Every test builds a small store in the same layout as the published copy:
one zarr group per recording, a ``data`` array of 10 s windows, and a
``metadata.tsv`` with one row per window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from helpers import assert_every_protocol_runs, assert_matched_pair

zarr = pytest.importorskip("zarr")


from eegeval.faced_hf import FACED_HF_EMOTIONS, load_faced_hf  # noqa: E402

SFREQ = 200.0
WIN = 2000                      # 10 s windows, as published
CHANNELS = ["Fp1", "Fp2", "Cz", "Oz"]
# (video_index, target, emotion_label, binary_label): 3 clips for each of 8 emotions, no neutral
TARGETS = {"Anger": 0, "Disgust": 1, "Fear": 2, "Sadness": 3,
           "Amusement": 5, "Inspiration": 6, "Joy": 7, "Tenderness": 8}
CLIPS = [(v, TARGETS[e], e, "negative" if TARGETS[e] < 4 else "positive")
         for e, first in (("Anger", 1), ("Disgust", 4), ("Fear", 7), ("Sadness", 10),
                          ("Amusement", 17), ("Inspiration", 20), ("Joy", 23), ("Tenderness", 26))
         for v in range(first, first + 3)]


def write_store(root, n_subjects=4, seed=0, windows_per_clip=None, gap_in=None, edit_meta=None, subject_ids=None):
    """Write ``n_subjects`` recordings. Clip ``v`` gets ``3 + v % 3`` windows unless overridden.

    ``edit_meta(i, frame)`` may return a changed metadata table for recording ``i``.
    """
    rng = np.random.default_rng(seed)
    store = root / "sourcedata" / "braindecode" / "dataset.zarr"
    for i in range(n_subjects):
        rows, data = [], []
        cursor = 1000
        for j in rng.permutation(len(CLIPS)):
            video, target, emotion, binary = CLIPS[j]
            n_win = (windows_per_clip or {}).get(video, 3 + video % 3)
            for w in range(n_win):
                start = cursor + w * WIN
                if gap_in == (i, video) and w == n_win - 1:
                    start += 500
                rows.append(dict(i_window_in_trial=w, i_start_in_trial=start, i_stop_in_trial=start + WIN,
                                 target=target, Valence=float(rng.uniform(0, 7)), Arousal=float(rng.uniform(0, 7)),
                                 binary_label=binary, emotion_label=emotion, video_index=video))
                # mark each window with its clip and position so the tail can be checked
                data.append(np.full((len(CHANNELS), WIN), video + w / 10.0, dtype=np.float32)
                            + rng.normal(0, 1.0, (len(CHANNELS), WIN)).astype(np.float32))
            cursor += n_win * WIN + 3000
        group = zarr.open_group(str(store / f"recording_{i}"), mode="w", attributes={
            "description": {"subject": f"{(subject_ids or list(range(n_subjects)))[i]:03d}"},
            "info": {"sfreq": SFREQ, "chs": [{"ch_name": c} for c in CHANNELS]},
        })
        arr = np.stack(data)
        group.create_array("data", data=arr, chunks=arr.shape)
        frame = pd.DataFrame(rows)
        if edit_meta is not None:
            frame = edit_meta(i, frame)
        frame.to_csv(store / f"recording_{i}" / "metadata.tsv", sep="\t")
    return root


@pytest.fixture
def store(tmp_path):
    return write_store(tmp_path)


def test_reads_subjects_channels_and_rate_from_the_store(store):
    ds = load_faced_hf(store, l_freq=None, h_freq=None)
    assert ds.subjects.tolist() == [0, 1, 2, 3]
    assert ds.ch_names == CHANNELS
    assert ds.sfreq == SFREQ
    assert ds.n_samples == int(4.0 * SFREQ)


def test_every_clip_gives_the_same_number_of_windows(store):
    """Clips differ in length. The matched stimulus pair needs equal trials per clip."""
    ds = load_faced_hf(store, l_freq=None, h_freq=None)
    per_clip = ds.meta.groupby(["subject", "stimulus"]).size()
    assert per_clip.nunique() == 1
    assert per_clip.iloc[0] == 7          # 30 s tail, 4 s windows
    assert len(per_clip) == 4 * 24


def test_windows_come_from_the_end_of_the_clip(store):
    """Video 2 has 5 ten-second windows; the 30 s tail is windows 2, 3 and 4."""
    ds = load_faced_hf(store, l_freq=None, h_freq=None, window_seconds=10.0, step_seconds=10.0)
    rows = ds.meta[(ds.meta["subject"] == 0) & (ds.meta["stimulus"] == 2)].index
    means = ds.X[rows].mean(axis=(1, 2))
    assert np.allclose(means, [2.2, 2.3, 2.4], atol=0.05)


def test_eight_emotions_and_no_neutral(store):
    ds = load_faced_hf(store, l_freq=None, h_freq=None)
    assert ds.class_names == FACED_HF_EMOTIONS
    assert "neutral" not in ds.class_names
    assert sorted(np.unique(ds.y).tolist()) == list(range(8))
    by_clip = ds.meta.assign(y=ds.y).groupby("stimulus")["y"].nunique()
    assert (by_clip == 1).all()
    assert ds.meta.assign(y=ds.y).groupby("y")["stimulus"].nunique().tolist() == [3] * 8
    assert ds.name == "faced_hf"


def test_valence_is_two_classes_of_twelve_clips(store):
    ds = load_faced_hf(store, coarse_valence=True, l_freq=None, h_freq=None)
    assert ds.class_names == ["negative", "positive"]
    assert ds.meta.assign(y=ds.y).groupby("y")["stimulus"].nunique().tolist() == [12, 12]
    assert ds.name == "faced_hf_valence"
    assert np.bincount(ds.y).tolist() == [len(ds.y) // 2] * 2


def test_order_follows_each_persons_own_presentation_order(store):
    ds = load_faced_hf(store, l_freq=None, h_freq=None)
    assert ds.meta["order"].is_monotonic_increasing
    seen = [tuple(g.drop_duplicates("stimulus")["stimulus"]) for _, g in ds.meta.groupby("subject")]
    assert len(set(seen)) > 1, "the fixture shuffles clips per person, and the loader must keep that order"
    assert (ds.meta["block"] == ds.meta["stimulus"]).all()


def test_ratings_are_kept_per_window(store):
    ds = load_faced_hf(store, l_freq=None, h_freq=None)
    assert {"valence_rating", "arousal_rating"} <= set(ds.meta.columns)
    assert ds.meta.groupby(["subject", "stimulus"])["valence_rating"].nunique().max() == 1


def test_label_note_says_which_copy_this_is(store):
    ds = load_faced_hf(store, l_freq=None, h_freq=None)
    assert "braindecode" in ds.label_note
    assert "neutral" in ds.label_note


def test_subject_filter(store):
    ds = load_faced_hf(store, subjects=[1, 3], l_freq=None, h_freq=None)
    assert ds.subjects.tolist() == [1, 3]
    with pytest.raises(ValueError, match="not in the store"):
        load_faced_hf(store, subjects=[9], l_freq=None, h_freq=None)


def test_missing_store_says_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="braindecode/faced"):
        load_faced_hf(tmp_path)


def test_clip_shorter_than_the_tail_is_refused(tmp_path):
    write_store(tmp_path, windows_per_clip={23: 2})
    with pytest.raises(ValueError, match="shorter than tail_seconds"):
        load_faced_hf(tmp_path, l_freq=None, h_freq=None)


def test_windows_that_do_not_join_up_are_refused(tmp_path):
    """The tail is rebuilt by joining consecutive windows; a gap would splice unrelated signal."""
    write_store(tmp_path, gap_in=(1, 5))
    with pytest.raises(ValueError, match="not contiguous"):
        load_faced_hf(tmp_path, l_freq=None, h_freq=None)


def test_metadata_rows_must_line_up_with_the_windows(tmp_path):
    """Row k describes window k. A reordered table would pair windows with the wrong clip."""
    write_store(tmp_path, edit_meta=lambda i, frame: frame.iloc[::-1] if i == 2 else frame)
    with pytest.raises(ValueError, match="do not line up"):
        load_faced_hf(tmp_path, l_freq=None, h_freq=None)


def test_a_clip_must_carry_the_same_valence_for_everyone(tmp_path):
    def flip(i, frame):
        relabelled = frame["binary_label"].where(frame["video_index"] != 5, "positive")
        return frame.assign(binary_label=relabelled) if i == 3 else frame

    write_store(tmp_path, edit_meta=flip)
    with pytest.raises(ValueError, match="clip 5 is 'negative' for one subject and 'positive'"):
        load_faced_hf(tmp_path, coarse_valence=True, l_freq=None, h_freq=None)


def test_a_window_of_the_wrong_length_is_refused(tmp_path):
    def stretch(i, frame):
        shifted = frame["i_stop_in_trial"] + (frame.index == len(frame) - 1) * 100
        return frame.assign(i_stop_in_trial=shifted) if i == 0 else frame

    write_store(tmp_path, edit_meta=stretch)
    with pytest.raises(ValueError, match="samples in the metadata"):
        load_faced_hf(tmp_path, l_freq=None, h_freq=None)


def test_two_recordings_for_one_person_are_refused(tmp_path):
    write_store(tmp_path, subject_ids=[0, 1, 1, 3])
    with pytest.raises(ValueError, match="more than one recording"):
        load_faced_hf(tmp_path, l_freq=None, h_freq=None)


def test_order_comes_from_sample_position_not_row_order(store):
    ds = load_faced_hf(store, l_freq=None, h_freq=None)
    meta = pd.read_csv(store / "sourcedata" / "braindecode" / "dataset.zarr" / "recording_1" / "metadata.tsv",
                       sep="\t", index_col=0)
    by_time = meta.sort_values("i_start_in_trial").drop_duplicates("video_index")["video_index"].tolist()
    got = ds.meta[ds.meta["subject"] == 1].sort_values("order").drop_duplicates("stimulus")["stimulus"].tolist()
    assert got == by_time


def test_filtering_runs_over_the_whole_clip(store):
    raw = load_faced_hf(store, l_freq=None, h_freq=None)
    filt = load_faced_hf(store)
    assert filt.X.shape == raw.X.shape
    assert abs(float(filt.X.mean())) < 0.5 < abs(float(raw.X.mean()))   # the per-clip offset is gone


@pytest.mark.parametrize("coarse", [False, True])
def test_every_protocol_passes_the_guards(store, coarse):
    assert_every_protocol_runs(load_faced_hf(store, coarse_valence=coarse, l_freq=None, h_freq=None))


def test_stimulus_pair_is_matched_on_real_clip_lengths(store):
    assert_matched_pair(load_faced_hf(store, l_freq=None, h_freq=None), n_folds=4 * 3, clips_per_fold=8)
