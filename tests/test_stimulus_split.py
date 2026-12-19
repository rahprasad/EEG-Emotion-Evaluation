"""Joint subject + stimulus holdout, and its size-matched control."""
import numpy as np
import pytest

from eegeval.data import load_synthetic
from eegeval.splits import (
    LeakageError,
    ProtocolError,
    assert_no_leakage,
    iter_protocol,
    leakage_report,
    leave_subject_and_stimulus_out,
)


@pytest.fixture(scope="module")
def ds():
    return load_synthetic(n_subjects=5, n_stimuli=12, trials_per_block=3, seed=2)


def test_default_synthetic_is_unchanged_by_the_stimulus_option():
    """The stimulus branch must not touch the random stream of the published table."""
    d = load_synthetic()
    assert "stimulus" not in d.meta.columns
    assert d.X.shape == (768, 16, 256)
    assert float(d.X.astype(np.float64).sum()) == pytest.approx(-897.5088592214015, abs=1e-3)
    assert np.bincount(d.y).tolist() == [320, 168, 280]


def test_stimulus_synthetic_structure(ds):
    assert ds.name == "synthetic_stim"
    per_subject = ds.meta.groupby("subject")["stimulus"].nunique()
    assert (per_subject == 12).all(), "every subject sees every stimulus"
    # one stimulus is one block per subject, and carries one class for everyone
    assert ds.meta.groupby(["subject", "block"])["stimulus"].nunique().max() == 1
    assert ds.meta.assign(y=ds.y).groupby("stimulus")["y"].nunique().max() == 1
    # presentation order differs between subjects
    first = ds.meta.sort_values("order").groupby("subject")["stimulus"].apply(lambda s: tuple(s.unique()))
    assert len(set(first)) > 1


def test_joint_holdout_is_subject_and_stimulus_clean(ds):
    folds = list(leave_subject_and_stimulus_out(ds, n_stimulus_folds=3))
    assert len(folds) == 5 * 3
    for fold in folds:
        assert_no_leakage(ds.meta, fold, subject_level=True, stimulus_level=True)
        assert ds.meta.loc[fold.test_idx, "subject"].nunique() == 1
        assert leakage_report(ds, fold)["frac_test_stimuli_seen"] == 0.0
    # every trial is tested exactly once across the grid
    tested = np.concatenate([f.test_idx for f in folds])
    assert sorted(tested) == list(range(ds.n_trials))


def test_control_shares_test_set_and_train_size_but_sees_the_stimuli(ds):
    joint = list(leave_subject_and_stimulus_out(ds, n_stimulus_folds=3))
    seen = list(leave_subject_and_stimulus_out(ds, n_stimulus_folds=3, control=True))
    assert [f.fold_id for f in joint] == [f.fold_id for f in seen]
    for a, b in zip(joint, seen):
        assert np.array_equal(a.test_idx, b.test_idx)
        assert len(a.train_idx) == len(b.train_idx)
        assert_no_leakage(ds.meta, b, subject_level=True)
        assert leakage_report(ds, b)["frac_test_stimuli_seen"] == 1.0
        with pytest.raises(LeakageError, match="stimul"):
            assert_no_leakage(ds.meta, b, subject_level=True, stimulus_level=True)


def test_stimulus_guard_catches_loso(ds):
    """Plain LOSO shows the held-out person clips the model trained on."""
    fold = next(iter_protocol(ds, "loso"))
    with pytest.raises(LeakageError, match="stimul"):
        assert_no_leakage(ds.meta, fold, subject_level=True, stimulus_level=True)


def test_stimulus_folds_keep_every_class_in_train(ds):
    for name in ("loso_stimulus", "loso_stimulus_seen"):
        folds = list(iter_protocol(ds, name))      # coverage guard runs inside
        assert folds
        for fold in folds:
            assert set(ds.y[fold.train_idx]) == {0, 1, 2}


def test_protocol_needs_stimulus_metadata():
    d = load_synthetic(n_subjects=3)
    with pytest.raises(ProtocolError, match="stimulus"):
        list(iter_protocol(d, "loso_stimulus"))
    fold = next(iter_protocol(d, "loso"))
    with pytest.raises(ProtocolError, match="stimulus"):
        assert_no_leakage(d.meta, fold, subject_level=True, stimulus_level=True)
    assert np.isnan(leakage_report(d, fold)["frac_test_stimuli_seen"])


def test_stimulus_folds_hold_out_equal_clips_per_class():
    """Regression: 4 clips per class over 3 folds left one class short in train
    and over-represented in test, which pushed accuracy below chance (0.251
    against 0.333) for a reason that had nothing to do with the stimuli."""
    from eegeval.splits import stimulus_folds
    d = load_synthetic(n_subjects=3, n_stimuli=18, trials_per_block=2, seed=5)
    stim_class = d.meta.assign(y=d.y).groupby("stimulus")["y"].first()
    folds = stimulus_folds(d, n_folds=3)
    assert sorted(np.concatenate(folds).tolist()) == list(range(18))
    for held in folds:
        assert np.bincount(stim_class.loc[held].to_numpy(), minlength=3).tolist() == [2, 2, 2]


def test_too_few_stimuli_is_an_error():
    with pytest.raises(ValueError, match="too few"):
        load_synthetic(n_subjects=3, n_stimuli=4)
    d = load_synthetic(n_subjects=3, n_stimuli=6, trials_per_block=2)
    with pytest.raises(ProtocolError, match="cannot make"):
        list(leave_subject_and_stimulus_out(d, n_stimulus_folds=7))


# --- review findings: the matched pair must be matched, or refuse to run ---

def test_one_stimulus_fold_is_an_error(ds):
    """One fold would hold out every clip and leave nothing to train on."""
    for control in (False, True):
        with pytest.raises(ProtocolError, match="at least 2"):
            list(leave_subject_and_stimulus_out(ds, n_stimulus_folds=1, control=control))


def test_two_stimulus_folds_still_form_a_matched_pair(ds):
    joint = list(leave_subject_and_stimulus_out(ds, n_stimulus_folds=2))
    seen = list(leave_subject_and_stimulus_out(ds, n_stimulus_folds=2, control=True))
    assert len(joint) == len(seen) == 2 * len(ds.subjects)
    for a, b in zip(joint, seen):
        assert np.array_equal(a.test_idx, b.test_idx) and len(a.train_idx) == len(b.train_idx)
        assert leakage_report(ds, a)["frac_test_stimuli_seen"] == 0.0
        assert leakage_report(ds, b)["frac_test_stimuli_seen"] == 1.0


def test_unequal_stimulus_folds_are_refused_by_both_protocols(ds):
    """Regression seed from review: 12 clips over 5 folds gives folds of 3, 3,
    2, 2, 2 clips. The control then drops a different number of clips than
    the holdout does, and 'seen minus held out' mixes the leak with train size."""
    for control in (False, True):
        with pytest.raises(ProtocolError, match="not size-matched"):
            list(leave_subject_and_stimulus_out(ds, n_stimulus_folds=5, control=control))


def test_a_subject_missing_a_stimulus_fold_is_refused(ds):
    """A silently skipped fold would change which trials the two columns cover."""
    from eegeval.splits import stimulus_folds
    held = stimulus_folds(ds, n_folds=3)[1]
    first = ds.subjects[0]
    keep = ~((ds.meta["subject"] == first) & ds.meta["stimulus"].isin(held)).to_numpy()
    holed = ds.subset(np.where(keep)[0])
    for control in (False, True):
        with pytest.raises(ProtocolError, match="no trials"):
            list(leave_subject_and_stimulus_out(holed, n_stimulus_folds=3, control=control))
