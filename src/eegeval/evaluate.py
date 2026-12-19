"""Run every (model, protocol) pair on one dataset and produce the comparison.

Output is a tidy DataFrame with one row per fold plus a summary table. The
summary is the thing that goes at the top of the README:

    model      naive_trial  block_kfold  within_subject  loso  inflation(naive-loso)
    bandpower  0.81         0.74         0.66            0.52  +0.29

Chance level is reported alongside so the numbers can't be misread, and a
second table shows, per protocol, what fraction of test blocks, test
subjects and (when known) test stimuli the model had already seen in
training. ``class_balance`` reports the label distribution those numbers
have to be read against.
"""
from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

from .data import EEGDataset
from .models import make_model
from .splits import iter_protocol, leakage_report

PROTOCOL_ORDER = ("naive_trial", "block_kfold", "within_subject", "loso")
STIMULUS_PROTOCOLS = ("loso_stimulus_seen", "loso_stimulus")
ALL_PROTOCOLS = PROTOCOL_ORDER + STIMULUS_PROTOCOLS


def protocols_for(ds: EEGDataset) -> list[str]:
    """The four core protocols, plus the stimulus pair when stimuli are known."""
    return list(PROTOCOL_ORDER) + (list(STIMULUS_PROTOCOLS) if ds.has_stimulus else [])


def chance_level(y: np.ndarray) -> float:
    """Majority-class rate — the honest 'chance' for imbalanced labels."""
    _, counts = np.unique(y, return_counts=True)
    return float(counts.max() / counts.sum())


def chance_by_protocol(ds: EEGDataset, protocols) -> pd.DataFrame:
    """Majority-class rate of each protocol's own pooled test set.

    The dataset-wide rate is the right baseline only for a protocol that
    tests every trial. ``within_subject`` tests each person's last blocks, so
    its test set has its own class mix and its own chance level. No model is
    fit here; the folds are rebuilt with the protocol defaults ``run`` uses.
    """
    rows = []
    for pname in protocols:
        y = np.concatenate([ds.y[fold.test_idx] for fold in iter_protocol(ds, pname)])
        rows.append(dict(protocol=pname, n_test=int(len(y)), chance=chance_level(y)))
    return pd.DataFrame(rows, columns=["protocol", "n_test", "chance"])


def trial_features(model, X: np.ndarray, batch: int = 256) -> np.ndarray | None:
    """Per-trial features for every trial, or None if the model has no such step.

    A model offers ``trial_features`` only when that step looks at one trial
    at a time and fits nothing, so computing it once for the whole dataset
    gives each fold exactly what it would have computed itself. Everything
    that is fitted (scaler, tangent-space reference, classifier) still sees
    training trials only, inside ``fit_features``. Batched to bound memory.
    """
    if not hasattr(model, "trial_features"):
        return None
    return np.concatenate([model.trial_features(X[i:i + batch]) for i in range(0, len(X), batch)])


def run(
    ds: EEGDataset,
    models: list[str],
    protocols: Sequence[str] = PROTOCOL_ORDER,
    model_kwargs: dict | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Fit a fresh model on every fold of every protocol.

    Returns one row per fold, and one confusion matrix per (model, protocol)
    pooled over that protocol's folds. ``model_kwargs`` maps a model name to
    constructor arguments; the same ones are used under every protocol.
    """
    model_kwargs = model_kwargs or {}
    rows = []
    confusions: dict[tuple[str, str], np.ndarray] = {}
    n_cls = len(ds.class_names)

    for mname in models:
        feats = trial_features(make_model(mname, ds.sfreq, **model_kwargs.get(mname, {})), ds.X)
        for pname in protocols:
            preds_all, true_all = [], []
            t0 = time.perf_counter()
            for fold in iter_protocol(ds, pname):
                model = make_model(mname, ds.sfreq, **model_kwargs.get(mname, {}))
                if feats is None:
                    model.fit(ds.X[fold.train_idx], ds.y[fold.train_idx])
                    pred = model.predict(ds.X[fold.test_idx])
                else:
                    model.fit_features(feats[fold.train_idx], ds.y[fold.train_idx])
                    pred = model.predict_features(feats[fold.test_idx])
                true = ds.y[fold.test_idx]
                preds_all.append(pred)
                true_all.append(true)
                lk = leakage_report(ds, fold)
                rows.append(dict(
                    model=mname, protocol=pname, fold=fold.fold_id,
                    n_train=len(fold.train_idx), n_test=len(fold.test_idx),
                    acc=accuracy_score(true, pred),
                    frac_test_blocks_leaked=lk["frac_test_blocks_leaked"],
                    frac_test_stimuli_seen=lk["frac_test_stimuli_seen"],
                    n_test_subjects=lk["test_subjects"],
                    test_subjects_seen_in_train=lk["test_subjects_seen_in_train"],
                ))
            elapsed = time.perf_counter() - t0
            P = np.concatenate(preds_all)
            T = np.concatenate(true_all)
            confusions[(mname, pname)] = confusion_matrix(T, P, labels=list(range(n_cls)))
            if verbose:
                print(f"[{mname:10s}] {pname:15s} "
                      f"acc={accuracy_score(T, P):.3f}  bal_acc={balanced_accuracy_score(T, P):.3f}  "
                      f"({elapsed:.1f}s)")

    return pd.DataFrame(rows), confusions


def summarize(df: pd.DataFrame, ds: EEGDataset) -> pd.DataFrame:
    """Pooled accuracy per (model, protocol), with the inflation column."""
    # pool by weighting each fold by its test size
    def pooled(g):
        return np.average(g["acc"], weights=g["n_test"])

    tbl = df.groupby(["model", "protocol"]).apply(pooled).unstack("protocol")
    order = [p for p in ALL_PROTOCOLS if p in tbl.columns]
    tbl = tbl[order]
    if "naive_trial" in tbl and "loso" in tbl:
        tbl["inflation_naive_minus_loso"] = tbl["naive_trial"] - tbl["loso"]
    if "loso_stimulus_seen" in tbl and "loso_stimulus" in tbl:
        tbl["stimulus_leak_seen_minus_held_out"] = tbl["loso_stimulus_seen"] - tbl["loso_stimulus"]
    tbl.attrs["chance"] = chance_level(ds.y)
    per_protocol = chance_by_protocol(ds, order)
    tbl.attrs["chance_by_protocol"] = dict(zip(per_protocol["protocol"], per_protocol["chance"]))
    tbl.attrs["n_test_by_protocol"] = dict(zip(per_protocol["protocol"], per_protocol["n_test"]))
    return tbl


def balanced_accuracy_table(confusions: dict) -> pd.DataFrame:
    """Pooled balanced accuracy per (model, protocol), from the pooled confusion matrices.

    Mean recall over the classes that appear in the test set: 1 / n_classes
    means no skill whatever the class balance. Read it next to accuracy when
    classes are unequal. A model with no skill that does not happen to answer
    the majority class every time scores *below* the majority-class rate on
    accuracy and at 1 / n_classes here.
    """
    rows: dict[str, dict[str, float]] = {}
    for (model, protocol), cm in confusions.items():
        support = cm.sum(axis=1)
        present = support > 0
        rows.setdefault(model, {})[protocol] = float(np.mean(np.diag(cm)[present] / support[present]))
    tbl = pd.DataFrame.from_dict(rows, orient="index")
    tbl.index.name = "model"
    return tbl[[p for p in ALL_PROTOCOLS if p in tbl.columns]]


def balanced_markdown(bal_acc: pd.DataFrame, n_classes: int) -> str:
    lines = [f"Balanced accuracy (mean per-class recall; {1 / n_classes:.3f} is no skill):", "",
             "| model | " + " | ".join(bal_acc.columns) + " |", "|---|" + "---|" * len(bal_acc.columns)]
    lines += [f"| {m} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |" for m, r in bal_acc.iterrows()]
    return "\n".join(lines)


def leakage_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per protocol: fraction of test blocks / subjects / stimuli already seen in train.

    Test-size-weighted across folds. This is the mechanism behind the
    accuracy table: 1.0 / 1.0 for naive_trial, 0.0 / 1.0 for block_kfold and
    within_subject, 0.0 / 0.0 for loso. The stimulus column appears only when
    the dataset records which stimulus each trial came from.
    """
    one_model = df[df["model"] == df["model"].iloc[0]]
    has_stim = "frac_test_stimuli_seen" in one_model and one_model["frac_test_stimuli_seen"].notna().all()

    def pooled(g):
        out = dict(
            test_blocks_seen=np.average(g["frac_test_blocks_leaked"], weights=g["n_test"]),
            test_subjects_seen=np.average(g["test_subjects_seen_in_train"] / g["n_test_subjects"],
                                          weights=g["n_test"]),
        )
        if has_stim:
            out["test_stimuli_seen"] = np.average(g["frac_test_stimuli_seen"], weights=g["n_test"])
        return pd.Series(out)

    tbl = one_model.groupby("protocol").apply(pooled)
    return tbl.loc[[p for p in ALL_PROTOCOLS if p in tbl.index]]


def class_balance(ds: EEGDataset) -> pd.DataFrame:
    """Trials per class, plus how far the majority rate moves between subjects.

    An accuracy means little without this. With self-rated labels the balance
    depends on the rating threshold and differs per person, so a subject whose
    ratings are 80% "high" hands a majority-vote model 0.80 for free.
    """
    counts = np.bincount(ds.y, minlength=len(ds.class_names))
    tbl = pd.DataFrame({"class": ds.class_names, "n": counts, "fraction": counts / counts.sum()})
    per_subject = pd.Series(ds.y).groupby(ds.meta["subject"].to_numpy()).agg(
        lambda v: np.bincount(v).max() / len(v))
    tbl.attrs["subject_majority_rate"] = dict(
        min=float(per_subject.min()), median=float(per_subject.median()), max=float(per_subject.max()))
    return tbl


def balance_markdown(bal: pd.DataFrame, label_note: str = "") -> str:
    lines = ["| class | trials | fraction |", "|---|---|---|"]
    lines += [f"| {r['class']} | {int(r['n'])} | {r['fraction']:.3f} |" for _, r in bal.iterrows()]
    spread = bal.attrs.get("subject_majority_rate")
    if spread:
        lines.append(f"\nMajority-class rate per-subject: min {spread['min']:.3f}, "
                     f"median {spread['median']:.3f}, max {spread['max']:.3f}")
    if label_note:
        lines.append(f"\nLabels: {label_note}")
    return "\n".join(lines)


def markdown_table(tbl: pd.DataFrame, leak: pd.DataFrame | None = None) -> str:
    chance = tbl.attrs.get("chance", float("nan"))
    lines = ["| model | " + " | ".join(tbl.columns) + " |",
             "|---|" + "---|" * len(tbl.columns)]
    for m, r in tbl.iterrows():
        lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")
    per_protocol = tbl.attrs.get("chance_by_protocol")
    if per_protocol:
        lines.append("| chance (that split's test set) | "
                     + " | ".join(f"{per_protocol[c]:.3f}" if c in per_protocol else "" for c in tbl.columns) + " |")
    lines.append(f"\nChance (majority class): {chance:.3f}")
    if leak is not None:
        stim = "test_stimuli_seen" in leak.columns
        lines += ["", "| protocol | test blocks seen in train | test subjects seen in train |"
                  + (" test stimuli seen in train |" if stim else ""),
                  "|---|---|---|" + ("---|" if stim else "")]
        for pname, r in leak.iterrows():
            lines.append(f"| {pname} | {r['test_blocks_seen']:.2f} | {r['test_subjects_seen']:.2f} |"
                         + (f" {r['test_stimuli_seen']:.2f} |" if stim else ""))
    return "\n".join(lines)
