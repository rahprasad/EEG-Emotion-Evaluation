"""Per-trial features are computed once per run, not once per fold.

That is only allowed because the cached step uses nothing but the trial
itself. These tests pin that: the cached path and the plain ``fit`` /
``predict`` path must give the same answers.
"""
from __future__ import annotations

import numpy as np
import pytest

from eegeval import evaluate
from eegeval.data import load_synthetic
from eegeval.evaluate import run, trial_features
from eegeval.models import make_model
from eegeval.splits import iter_protocol

MODELS = ["bandpower", "riemann"]


@pytest.fixture(scope="module")
def ds():
    return load_synthetic(n_subjects=4, seed=3)


@pytest.mark.parametrize("name", MODELS)
def test_trial_features_do_not_depend_on_the_other_trials(ds, name):
    """The condition that makes caching leak-free: no statistic is shared across trials."""
    model = make_model(name, ds.sfreq)
    together = model.trial_features(ds.X[:40])
    alone = np.concatenate([model.trial_features(ds.X[i:i + 1]) for i in range(40)])
    reordered = model.trial_features(ds.X[:40][::-1])[::-1]
    assert np.array_equal(together, alone)
    assert np.array_equal(together, reordered)


@pytest.mark.parametrize("name", MODELS)
def test_cached_features_give_the_same_predictions_as_fitting_on_raw_trials(ds, name):
    fold = next(iter_protocol(ds, "loso"))
    plain = make_model(name, ds.sfreq).fit(ds.X[fold.train_idx], ds.y[fold.train_idx])
    cached = make_model(name, ds.sfreq)
    feats = trial_features(cached, ds.X, batch=37)        # a batch size that does not divide the trials
    cached.fit_features(feats[fold.train_idx], ds.y[fold.train_idx])
    assert np.array_equal(plain.predict(ds.X[fold.test_idx]), cached.predict_features(feats[fold.test_idx]))
    assert np.allclose(plain.predict_proba(ds.X[fold.test_idx]),
                       cached.clf_.predict_proba(feats[fold.test_idx]))


@pytest.mark.parametrize("name", MODELS)
def test_run_reports_the_same_folds_with_and_without_the_cache(ds, name, monkeypatch):
    protocols = ["naive_trial", "within_subject", "loso"]
    cached, cached_conf = run(ds, [name], protocols, verbose=False)
    monkeypatch.setattr(evaluate, "trial_features", lambda model, X, batch=0: None)
    plain, plain_conf = run(ds, [name], protocols, verbose=False)
    assert cached["acc"].tolist() == plain["acc"].tolist()
    for key in plain_conf:
        assert np.array_equal(cached_conf[key], plain_conf[key])


def test_a_model_without_per_trial_features_is_fitted_on_raw_trials(ds):
    class Majority:
        def fit(self, X, y):
            assert X.ndim == 3
            self.label_ = int(np.bincount(y).argmax())
            return self

        def predict(self, X):
            return np.full(len(X), self.label_)

    assert trial_features(Majority(), ds.X) is None
