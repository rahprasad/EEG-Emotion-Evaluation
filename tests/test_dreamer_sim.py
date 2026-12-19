"""The simulated recording on DREAMER's design.

DREAMER's design is public; its recordings are not in this repo. These tests
pin the simulation to that design, prove it goes through the same loader code
the real file will, and check the two things it exists to show: a rehearsal
of the six protocols on self-rated labels, and a null control (arousal has no
planted signal, so anything above chance there is leakage).
"""
import numpy as np
import pandas as pd
import pytest
from helpers import assert_every_protocol_runs, assert_matched_pair

from eegeval.data import DREAMER_CHANNELS, load_dreamer
from eegeval.dreamer_sim import (
    CLIP_SECONDS,
    EMOTIONS,
    N_CLIPS,
    N_SUBJECTS,
    SFREQ,
    clip_emotions,
    load_dreamer_sim,
    save_dreamer_mat,
    simulate_dreamer,
    simulate_ratings,
)
from eegeval.evaluate import (
    balanced_accuracy_table,
    chance_by_protocol,
    class_balance,
    protocols_for,
    run,
    summarize,
)

# small enough to fit models in a test, same 18-clip design
SMALL = dict(n_subjects=8, clip_seconds=20.0)
SMALL_WINDOWS = dict(tail_seconds=16.0, window_seconds=4.0, step_seconds=4.0)


@pytest.fixture(scope="module")
def small_valence():
    return load_dreamer_sim(target="valence", **SMALL, **SMALL_WINDOWS)


@pytest.fixture(scope="module")
def small_arousal_summary():
    ds = load_dreamer_sim(target="arousal", **SMALL, **SMALL_WINDOWS)
    df, confusions = run(ds, ["bandpower"], protocols_for(ds), verbose=False)
    return summarize(df, ds), balanced_accuracy_table(confusions)


def test_design_matches_the_published_dreamer_design():
    """23 people, 18 clips, 14 Emotiv channels at 128 Hz, two clips per target emotion."""
    assert (N_SUBJECTS, N_CLIPS, SFREQ) == (23, 18, 128.0)
    assert len(EMOTIONS) == 9
    assert sorted(pd.Series(clip_emotions()).value_counts().tolist()) == [2] * 9
    number, first = next(simulate_dreamer())
    assert number == 1
    assert len(first.stimuli) == 18
    assert all(clip.shape == (int(CLIP_SECONDS * SFREQ), len(DREAMER_CHANNELS)) for clip in first.stimuli)
    ratings = simulate_ratings()
    assert set(ratings) == {"valence", "arousal", "dominance"}
    assert all(r.shape == (23, 18) for r in ratings.values())


def test_ratings_are_whole_numbers_from_one_to_five():
    for scale, r in simulate_ratings().items():
        assert np.array_equal(r, np.rint(r)), scale
        assert r.min() >= 1 and r.max() <= 5, scale


def test_labels_are_self_ratings_not_one_class_per_clip(small_valence):
    """The property the block-structure benchmarks lack and real DREAMER has.

    People disagree about the same clip, and no two people have the same
    class balance, so chance has to be read per split and per person.
    """
    per_clip = pd.Series(small_valence.y).groupby(small_valence.meta["stimulus"].to_numpy()).nunique()
    assert (per_clip == 2).sum() >= 6            # people disagree on a third of the clips or more
    spread = class_balance(small_valence).attrs["subject_majority_rate"]
    assert spread["max"] > spread["min"]


def test_valence_and_arousal_clip_means_are_uncorrelated_by_design():
    """Otherwise the planted valence signal could decode arousal and spoil the null control."""
    valence = np.array([e[1] for e in EMOTIONS])
    arousal = np.array([e[2] for e in EMOTIONS])
    assert np.corrcoef(valence, arousal)[0, 1] == pytest.approx(0.0, abs=1e-12)


def test_generated_ratings_follow_the_clip_design():
    """Behavioural twin of the design check: valence tracks the clip's sign, arousal does not track valence."""
    ratings = simulate_ratings()
    valence_mean = np.array([e[1] for e in EMOTIONS])[np.arange(N_CLIPS) % len(EMOTIONS)]
    clip_valence, clip_arousal = ratings["valence"].mean(axis=0), ratings["arousal"].mean(axis=0)
    assert np.corrcoef(valence_mean, clip_valence)[0, 1] > 0.9
    assert abs(np.corrcoef(clip_valence, clip_arousal)[0, 1]) < 0.3


def test_clip_count_must_cover_every_emotion_equally():
    with pytest.raises(ValueError, match="multiple of 9"):
        simulate_ratings(n_clips=10)
    with pytest.raises(ValueError, match="multiple of 9"):
        next(simulate_dreamer(n_clips=20))


def test_saved_file_states_the_rate_it_was_simulated_at(tmp_path):
    """The loader trusts the file's sampling rate, so the writer may not assume one."""
    with pytest.raises(TypeError):
        save_dreamer_mat(tmp_path / "x.mat", simulate_dreamer(n_subjects=1, clip_seconds=5.0))
    path = save_dreamer_mat(tmp_path / "DREAMER.mat",
                            simulate_dreamer(n_subjects=2, clip_seconds=10.0, sfreq=64.0), sfreq=64.0)
    ds = load_dreamer(path, tail_seconds=8.0, window_seconds=4.0, step_seconds=4.0)
    assert ds.sfreq == 64.0 and ds.n_samples == 4 * 64


def test_same_seed_same_recording_and_a_new_seed_differs():
    kw = dict(n_subjects=2, clip_seconds=6.0, tail_seconds=4.0)
    a, b, c = load_dreamer_sim(seed=3, **kw), load_dreamer_sim(seed=3, **kw), load_dreamer_sim(seed=4, **kw)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.y, b.y)
    assert not np.array_equal(a.X, c.X)


def test_signal_settings_do_not_change_who_rated_what():
    """Ratings come from their own random stream, so an ablation compares like with like."""
    kw = dict(n_subjects=4, clip_seconds=6.0, tail_seconds=4.0)
    planted, ablated = load_dreamer_sim(**kw), load_dreamer_sim(stimulus_snr=0.0, valence_snr=0.0, **kw)
    assert np.array_equal(planted.meta["score"], ablated.meta["score"])
    assert np.array_equal(planted.y, ablated.y)
    assert not np.array_equal(planted.X, ablated.X)


def test_simulation_goes_through_the_real_file_loader(tmp_path):
    """Written to the documented DREAMER.mat layout and read back by ``load_dreamer``."""
    kw = dict(n_subjects=3, clip_seconds=10.0)
    windows = dict(tail_seconds=8.0, window_seconds=4.0, step_seconds=4.0)
    path = save_dreamer_mat(tmp_path / "DREAMER.mat", simulate_dreamer(**kw), sfreq=SFREQ)
    for target in ("valence", "arousal"):
        from_file = load_dreamer(path, target=target, **windows)
        direct = load_dreamer_sim(target=target, **kw, **windows)
        assert from_file.name == f"dreamer_{target}" and direct.name == f"dreamer_sim_{target}"
        assert from_file.ch_names == direct.ch_names == DREAMER_CHANNELS
        assert np.allclose(from_file.X, direct.X)
        assert np.array_equal(from_file.y, direct.y)
        pd.testing.assert_frame_equal(from_file.meta, direct.meta)


def test_the_label_note_says_the_data_is_generated(small_valence):
    assert "simulated" in small_valence.label_note and "none of it is DREAMER data" in small_valence.label_note
    assert small_valence.name == "dreamer_sim_valence"


def test_every_protocol_passes_its_guards_on_self_rated_labels(small_valence):
    """Six protocols on unbalanced, per-person labels: every fold guarded, none refused."""
    assert len(protocols_for(small_valence)) == 6
    assert_every_protocol_runs(small_valence)


def test_stimulus_pair_stays_matched_on_the_dreamer_design(small_valence):
    assert_matched_pair(small_valence, n_folds=8 * 3, clips_per_fold=6)      # 18 clips in 3 folds


def test_chance_is_not_one_half_and_differs_for_within_subject(small_valence):
    chance = chance_by_protocol(small_valence, protocols_for(small_valence)).set_index("protocol")["chance"]
    assert chance["loso"] > 0.55
    assert chance["within_subject"] != chance["loso"]


def test_arousal_has_no_signal_so_new_people_on_new_clips_sit_at_chance(small_arousal_summary):
    """Null control: nothing in the signal follows arousal.

    With person and clips both held out there is nothing to exploit, so the
    score must not beat the majority-class rate.
    """
    tbl, balanced = small_arousal_summary
    chance = tbl.attrs["chance_by_protocol"]["loso_stimulus"]
    assert tbl.loc["bandpower", "loso_stimulus"] <= chance + 0.03
    # two-sided: no skill is balanced accuracy near one half, not merely "low"
    assert balanced.loc["bandpower", "loso_stimulus"] == pytest.approx(0.5, abs=0.10)


def test_arousal_decodes_under_a_naive_split_with_no_signal_behind_it(small_arousal_summary):
    """The null control's point: a leaky split scores well on a label the signal knows nothing about.

    Windows of one clip viewing share a label and that viewing's channel
    gains, and a shuffled split puts them on both sides. The stimulus leak on
    this label is real at 23 subjects but too noisy to pin at this size
    (0.05 to 0.11 over seeds 0 to 2 there, -0.01 to 0.11 here), so it is
    reported from the full run and not asserted in a unit test.
    """
    tbl, _ = small_arousal_summary
    chance = tbl.attrs["chance_by_protocol"]["naive_trial"]
    assert tbl.loc["bandpower", "naive_trial"] >= chance + 0.05
    assert tbl.loc["bandpower", "inflation_naive_minus_loso"] >= 0.10
