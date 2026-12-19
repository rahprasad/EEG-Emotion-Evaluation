"""Checks every dataset with shared clips has to pass, whatever loader built it."""
import numpy as np

from eegeval.evaluate import protocols_for
from eegeval.splits import iter_protocol


def assert_every_protocol_runs(ds) -> None:
    """Every fold of every protocol clears the guards, and the pooled test folds cover every trial once."""
    for name in protocols_for(ds):
        tested = np.concatenate([fold.test_idx for fold in iter_protocol(ds, name)])
        if name != "within_subject":           # which tests each person's last blocks only
            assert sorted(tested) == list(range(ds.n_trials)), name


def assert_matched_pair(ds, n_folds: int, clips_per_fold: int) -> None:
    """``loso_stimulus`` and its control test the same trials and train on the same number of them."""
    held = list(iter_protocol(ds, "loso_stimulus"))
    seen = list(iter_protocol(ds, "loso_stimulus_seen"))
    assert len(held) == len(seen) == n_folds
    for a, b in zip(held, seen):
        assert np.array_equal(a.test_idx, b.test_idx)
        assert len(a.train_idx) == len(b.train_idx)
        assert ds.meta.loc[a.test_idx, "stimulus"].nunique() == clips_per_fold
