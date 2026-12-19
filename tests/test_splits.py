"""The guards are the product. These tests prove they fire."""
import numpy as np
import pandas as pd
import pytest

from eegeval.data import EEGDataset, load_synthetic
from eegeval.splits import (
    ClassCoverageError,
    Fold,
    LeakageError,
    assert_no_leakage,
    assert_train_covers_test_classes,
    block_kfold,
    iter_protocol,
    leave_one_subject_out,
    naive_trial_split,
    within_subject_temporal,
)


@pytest.fixture(scope="module")
def ds():
    return load_synthetic(n_subjects=6, n_sessions=2, n_blocks_per_session=3, trials_per_block=4, seed=1)


def _faced_like(n_subjects=3, per_class=(3, 3, 4), windows=5):
    """Class-pure blocks in contiguous class order, like FACED clips.

    Every subject sees class 0 clips first and class 2 clips last, so a
    label-blind temporal holdout would put only class 2 in test.
    """
    rows, ys = [], []
    order = 0
    for s in range(n_subjects):
        block = 0
        for c, n in enumerate(per_class):
            for _ in range(n):
                for _ in range(windows):
                    rows.append(dict(subject=s, session=0, block=block, order=order))
                    ys.append(c)
                    order += 1
                block += 1
    n = len(rows)
    return EEGDataset(X=np.zeros((n, 2, 8), np.float32), y=np.asarray(ys), meta=pd.DataFrame(rows),
                      sfreq=8.0, ch_names=["a", "b"], class_names=["neg", "neu", "pos"], name="faced_like")


def test_naive_split_leaks_blocks(ds):
    """The tutorial split must trip the block guard — that is the whole point."""
    fold = next(naive_trial_split(ds))
    with pytest.raises(LeakageError, match="block leakage"):
        assert_no_leakage(ds.meta, fold, subject_level=False)


def test_block_kfold_is_block_clean_but_shares_subjects(ds):
    folds = list(block_kfold(ds))
    assert len(folds) == 5
    for fold in folds:
        assert_no_leakage(ds.meta, fold, subject_level=False)
        with pytest.raises(LeakageError, match="not subject-independent"):
            assert_no_leakage(ds.meta, fold, subject_level=True)
    # every trial tested exactly once
    tested = np.concatenate([f.test_idx for f in folds])
    assert sorted(tested) == list(range(ds.n_trials))


def test_within_subject_is_block_clean_and_temporal_per_class(ds):
    for fold in within_subject_temporal(ds):
        assert_no_leakage(ds.meta, fold, subject_level=False)
        assert_train_covers_test_classes(ds.y, fold)
        # within each class, every test trial comes after every train trial
        for c in np.unique(ds.y[fold.test_idx]):
            tr_c = fold.train_idx[ds.y[fold.train_idx] == c]
            te_c = fold.test_idx[ds.y[fold.test_idx] == c]
            assert ds.meta.loc[te_c, "order"].min() > ds.meta.loc[tr_c, "order"].max(), \
                f"{fold.fold_id}/class{c}: test precedes train in time"


def test_within_subject_survives_faced_clip_order():
    """Regression: class-pure blocks in class order used to leave test-only classes."""
    d = _faced_like()
    folds = list(iter_protocol(d, "within_subject"))
    assert len(folds) == 3
    for fold in folds:
        assert set(d.y[fold.test_idx]) == {0, 1, 2}
        assert set(d.y[fold.train_idx]) == {0, 1, 2}
        # test blocks are the last clip of each class: 3 test blocks of 5 windows
        assert len(fold.test_idx) == 15


def test_class_coverage_guard_fires():
    d = _faced_like()
    # label-blind temporal holdout on subject 0: last 4 blocks are every class-2 clip
    sub = d.meta[d.meta["subject"] == 0]
    te = sub.index[sub["block"] >= 6].to_numpy()
    tr = sub.index[sub["block"] < 6].to_numpy()
    with pytest.raises(ClassCoverageError, match="never appear in train"):
        assert_train_covers_test_classes(d.y, Fold("within_subject", "sub0", tr, te))


def test_loso_is_subject_clean(ds):
    for fold in leave_one_subject_out(ds):
        assert_no_leakage(ds.meta, fold, subject_level=True)
        assert len(set(ds.meta.loc[fold.test_idx, "subject"])) == 1


def test_loso_guard_catches_subject_overlap(ds):
    fold = next(leave_one_subject_out(ds))
    # corrupt it: move one test trial into train
    bad_train = np.concatenate([fold.train_idx, fold.test_idx[:1]])
    bad = Fold(fold.protocol, fold.fold_id, bad_train, fold.test_idx)
    with pytest.raises(LeakageError):
        assert_no_leakage(ds.meta, bad, subject_level=True)





def test_protocol_ordering_on_synthetic():
    """Sanity: with subject/block structure present, naive >= block_kfold >= loso.
    This is a smoke test of the harness, not a claim about any real dataset."""
    from eegeval.evaluate import leakage_table, run, summarize
    d = load_synthetic(n_subjects=8, seed=3)
    df, _ = run(d, ["bandpower"], verbose=False)
    t = summarize(df, d).loc["bandpower"]
    assert t["naive_trial"] >= t["block_kfold"] - 0.05
    assert t["block_kfold"] >= t["loso"] - 0.05
    lk = leakage_table(df)
    assert lk.loc["naive_trial", "test_blocks_seen"] == pytest.approx(1.0)
    assert lk.loc["block_kfold", "test_blocks_seen"] == 0.0
    assert lk.loc["block_kfold", "test_subjects_seen"] == pytest.approx(1.0)
    assert lk.loc["loso", "test_subjects_seen"] == 0.0
