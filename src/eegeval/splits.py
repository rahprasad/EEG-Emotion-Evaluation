"""Evaluation protocols.

Ways to split the same data, in order of increasing honesty:

  naive_trial        : shuffle trials, k-fold. What most tutorial repos do.
                       Leaks across blocks (same clip / same run), across
                       subjects, and across time (slow drift). Inflated.

  block_kfold        : k-fold over (subject, session, block) groups. Subjects
                       are still on both sides, blocks are not. Same training
                       population as naive_trial, so naive - block_kfold is
                       the block leak alone and block_kfold - loso is the
                       subject leak alone.

  within_subject     : per subject, hold out the LAST block(s) in acquisition
                       order. No block appears on both sides. Answers
                       "can we decode this person after calibrating on them?"
                       When blocks are class-pure (one clip = one emotion) the
                       holdout is the last block(s) OF EACH CLASS, otherwise
                       the training set would be missing whole classes.

  loso               : leave-one-subject-out. Train on everyone else, test on
                       the held-out person. Answers "does this generalize to
                       someone we've never seen?" — which is the question a
                       foundation model of emotion has to answer.

  loso_stimulus      : leave one subject AND a set of stimuli out together.
                       Train on other people watching other clips, test on
                       the held-out person watching the held-out clips. In
                       affect datasets everyone watches the same few clips,
                       so plain LOSO still tests on clips the model trained
                       on. Needs a ``stimulus`` column.

  loso_stimulus_seen : the control for the row above. Same test trials, same
                       training-set size, but the clips removed from train
                       are a different set, so the test clips were seen.
                       seen - held-out is the stimulus leak with training
                       size held fixed. Comparing loso_stimulus to plain loso
                       instead would mix that leak with a smaller train set.

Every protocol yields (train_idx, test_idx) pairs and every pair is run
through ``assert_no_leakage`` and ``assert_train_covers_test_classes`` before
it is used. If a guard fires, that is the result — the protocol is wrong,
not the guard.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import EEGDataset


@dataclass(frozen=True)
class Fold:
    protocol: str
    fold_id: str
    train_idx: np.ndarray
    test_idx: np.ndarray


class ProtocolError(AssertionError):
    """A fold that must not be evaluated."""


class LeakageError(ProtocolError):
    pass


class ClassCoverageError(ProtocolError):
    """Test set contains a class the training set never saw.

    Not leakage, but the same failure mode from the other side: the number
    that comes out is meaningless. Happens whenever blocks are class-pure
    and a temporal holdout takes the last blocks without looking at labels.
    """


def assert_train_covers_test_classes(y: np.ndarray, fold: Fold) -> None:
    missing = set(np.unique(y[fold.test_idx])) - set(np.unique(y[fold.train_idx]))
    if missing:
        raise ClassCoverageError(
            f"{fold.protocol}/{fold.fold_id}: test classes {sorted(missing)} "
            f"never appear in train — fold is unlearnable"
        )


def assert_no_leakage(meta: pd.DataFrame, fold: Fold, *, subject_level: bool,
                      stimulus_level: bool = False) -> None:
    """Hard guards. Raise rather than warn."""
    tr, te = fold.train_idx, fold.test_idx
    if len(np.intersect1d(tr, te)):
        raise LeakageError(f"{fold.protocol}/{fold.fold_id}: trial indices overlap")

    tr_blocks = set(zip(meta.loc[tr, "subject"], meta.loc[tr, "session"], meta.loc[tr, "block"]))
    te_blocks = set(zip(meta.loc[te, "subject"], meta.loc[te, "session"], meta.loc[te, "block"]))
    shared = tr_blocks & te_blocks
    if shared:
        raise LeakageError(
            f"{fold.protocol}/{fold.fold_id}: {len(shared)} (subject, session, block) "
            f"groups appear in both train and test — block leakage"
        )

    if subject_level:
        shared_subj = set(meta.loc[tr, "subject"]) & set(meta.loc[te, "subject"])
        if shared_subj:
            raise LeakageError(
                f"{fold.protocol}/{fold.fold_id}: subjects {sorted(shared_subj)} "
                f"appear in both train and test — not subject-independent"
            )

    if stimulus_level:
        _require_stimulus(meta, f"{fold.protocol}/{fold.fold_id}")
        shared_stim = set(meta.loc[tr, "stimulus"]) & set(meta.loc[te, "stimulus"])
        if shared_stim:
            raise LeakageError(
                f"{fold.protocol}/{fold.fold_id}: {len(shared_stim)} stimuli appear in both "
                f"train and test — stimulus leakage"
            )


def _require_stimulus(meta: pd.DataFrame, where: str) -> None:
    if "stimulus" not in meta.columns:
        raise ProtocolError(
            f"{where}: dataset has no 'stimulus' column, so a stimulus holdout cannot be "
            f"built or checked"
        )


# --------------------------------------------------------------------------- #

def naive_trial_split(ds: EEGDataset, n_folds: int = 5, seed: int = 0) -> Iterator[Fold]:
    """The leaky baseline. Included so its inflation can be measured, not used."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(ds.n_trials)
    parts = np.array_split(idx, n_folds)
    for k, te in enumerate(parts):
        tr = np.concatenate([p for j, p in enumerate(parts) if j != k])
        yield Fold("naive_trial", f"fold{k}", np.sort(tr), np.sort(te))


def within_subject_temporal(ds: EEGDataset, test_fraction: float = 0.25) -> Iterator[Fold]:
    """Per subject: train on the earliest blocks, test on the latest.

    Splits on *block* boundaries in acquisition order, so no block is on both
    sides. One fold per subject; aggregate by concatenating predictions.

    If every block carries a single label (FACED: one clip, one emotion),
    the last ``test_fraction`` of blocks *per class* is held out, so test
    always comes after train within a class and train still covers every
    class. A class with only one block for a subject stays in train. If
    blocks are class-mixed (PhysioNet runs), the last fraction of blocks is
    held out globally, which is the stricter temporal split.
    """
    meta = ds.meta
    for s in ds.subjects:
        mask = (meta["subject"] == s).to_numpy()
        sub = meta[mask].assign(y=ds.y[mask])
        per_block = sub.groupby(["session", "block"]).agg(first=("order", "min"), n_cls=("y", "nunique"),
                                                          cls=("y", "first"))
        if per_block["n_cls"].max() == 1:
            groups = [g.sort_values("first").index.tolist() for _, g in per_block.groupby("cls")]
        else:
            groups = [per_block.sort_values("first").index.tolist()]
        test_blocks: set = set()
        for blocks in groups:
            n_test = max(1, int(round(len(blocks) * test_fraction)))
            if len(blocks) - n_test < 1:
                continue
            test_blocks |= set(blocks[-n_test:])
        if not test_blocks:
            continue
        key = list(zip(sub["session"], sub["block"]))
        is_test = np.array([k in test_blocks for k in key])
        te = sub.index.to_numpy()[is_test]
        tr = sub.index.to_numpy()[~is_test]
        yield Fold("within_subject", f"sub{s}", tr, te)


def block_kfold(ds: EEGDataset, n_folds: int = 5, seed: int = 0) -> Iterator[Fold]:
    """k-fold over (subject, session, block) groups, subjects shared.

    Block-clean but not subject-clean, with the same training population as
    ``naive_trial``. The gap between the two is the block leak alone.
    """
    rng = np.random.default_rng(seed)
    grp = ds.meta.groupby(["subject", "session", "block"]).ngroup().to_numpy()
    uniq = rng.permutation(np.unique(grp))
    for k, te_groups in enumerate(np.array_split(uniq, n_folds)):
        is_test = np.isin(grp, te_groups)
        yield Fold("block_kfold", f"fold{k}", np.where(~is_test)[0], np.where(is_test)[0])


def leave_one_subject_out(ds: EEGDataset) -> Iterator[Fold]:
    subj = ds.meta["subject"].to_numpy()
    for s in ds.subjects:
        te = np.where(subj == s)[0]
        tr = np.where(subj != s)[0]
        yield Fold("loso", f"sub{s}", tr, te)


def stimulus_folds(ds: EEGDataset, n_folds: int = 3, seed: int = 0) -> list[np.ndarray]:
    """Partition stimulus ids into ``n_folds`` sets, spreading classes evenly.

    Stimuli are grouped by their majority label, shuffled within the group,
    and dealt round-robin, so each fold removes about the same number of
    clips of every class and the rest still covers every class.

    Pick ``n_folds`` so it divides the number of clips per class. If it does
    not, some fold removes more clips of one class than of the others: that
    class is then short in train and over-represented in test, and accuracy
    drops below chance for reasons unrelated to the stimuli. Labels that
    differ per subject for the same clip (self-ratings) cannot be balanced
    exactly; read ``bal_acc`` and the class balance next to the result.
    """
    _require_stimulus(ds.meta, "stimulus_folds")
    if n_folds < 2:
        raise ProtocolError(
            f"stimulus holdout needs at least 2 stimulus folds, got {n_folds}: one fold "
            f"would hold out every stimulus and leave nothing to train on"
        )
    labelled = ds.meta[["stimulus"]].assign(y=ds.y)
    majority = labelled.groupby("stimulus")["y"].agg(lambda v: int(np.bincount(v).argmax()))
    if len(majority) < n_folds:
        raise ProtocolError(f"{len(majority)} stimuli cannot make {n_folds} folds")
    rng = np.random.default_rng(seed)
    dealt = [s for _, group in majority.groupby(majority) for s in rng.permutation(group.index.to_numpy())]
    return [np.asarray(dealt[k::n_folds]) for k in range(n_folds)]


def leave_subject_and_stimulus_out(ds: EEGDataset, n_stimulus_folds: int = 3, seed: int = 0,
                                   control: bool = False) -> Iterator[Fold]:
    """Hold out one subject and one stimulus fold together.

    One fold per (subject, stimulus fold): test is that subject's trials on
    those stimuli; train is everyone else on the remaining stimuli. The
    held-out subject's other trials and the other subjects' trials on the
    held-out stimuli are used by neither side.

    ``control=True`` keeps the same test trials and drops the *next* stimulus
    fold from train instead, so train is the same size but contains the test
    stimuli. The two are a matched pair and the difference between them is
    only meaningful if they stay matched, so both variants build both train
    sets and raise ``ProtocolError`` instead of yielding when:

    - a subject has no trials on a stimulus fold (a skipped fold would change
      which trials the two columns cover),
    - the two train sets differ in size (unequal stimulus folds, or subjects
      with unequal trials per stimulus),
    - the control's train set does not contain every test stimulus.
    """
    name = "loso_stimulus_seen" if control else "loso_stimulus"
    folds = stimulus_folds(ds, n_stimulus_folds, seed)
    subj = ds.meta["subject"].to_numpy()
    stim = ds.meta["stimulus"].to_numpy()
    for s in ds.subjects:
        others = subj != s
        for k, held in enumerate(folds):
            fold_id = f"sub{s}_stim{k}"
            te = np.where((subj == s) & np.isin(stim, held))[0]
            if len(te) == 0:
                raise ProtocolError(
                    f"{fold_id}: subject {s} has no trials on stimulus fold {k} {sorted(held.tolist())}")
            tr_held = np.where(others & ~np.isin(stim, held))[0]
            tr_seen = np.where(others & ~np.isin(stim, folds[(k + 1) % len(folds)]))[0]
            if len(tr_held) != len(tr_seen):
                raise ProtocolError(
                    f"{fold_id}: the stimulus holdout and its control are not size-matched "
                    f"({len(tr_held)} against {len(tr_seen)} training trials). Use a fold count "
                    f"that divides the number of stimuli, and check every subject has the same "
                    f"number of trials per stimulus."
                )
            if len(tr_held) == 0:
                raise ProtocolError(f"{fold_id}: no training trials left")
            if not np.isin(np.unique(stim[te]), stim[tr_seen]).all():
                raise ProtocolError(f"{fold_id}: the control's train set is missing a test stimulus")
            yield Fold(name, fold_id, tr_seen if control else tr_held, te)


def _stimulus_control(ds: EEGDataset, **kwargs) -> Iterator[Fold]:
    return leave_subject_and_stimulus_out(ds, control=True, **kwargs)


PROTOCOLS = {
    "naive_trial": (naive_trial_split, dict(subject_level=False)),
    "block_kfold": (block_kfold, dict(subject_level=False)),
    "within_subject": (within_subject_temporal, dict(subject_level=False)),
    "loso": (leave_one_subject_out, dict(subject_level=True)),
    "loso_stimulus_seen": (_stimulus_control, dict(subject_level=True)),
    "loso_stimulus": (leave_subject_and_stimulus_out, dict(subject_level=True, stimulus_level=True)),
}


def iter_protocol(ds: EEGDataset, name: str, **kwargs) -> Iterator[Fold]:
    """Yield folds for a protocol, guarding each one.

    ``naive_trial`` is expected to trip the block guard — that is the point of
    including it. It is yielded with guards disabled and flagged as leaky so
    the report can show what a leaky number looks like.
    """
    fn, guard_kw = PROTOCOLS[name]
    for fold in fn(ds, **kwargs):
        if name != "naive_trial":
            assert_no_leakage(ds.meta, fold, **guard_kw)
        assert_train_covers_test_classes(ds.y, fold)
        yield fold


def leakage_report(ds: EEGDataset, fold: Fold) -> dict:
    """Quantify how leaky a fold is — for the naive baseline, this is the story."""
    meta = ds.meta
    tr, te = fold.train_idx, fold.test_idx
    tr_blocks = set(zip(meta.loc[tr, "subject"], meta.loc[tr, "session"], meta.loc[tr, "block"]))
    te_blocks = set(zip(meta.loc[te, "subject"], meta.loc[te, "session"], meta.loc[te, "block"]))
    shared_blocks = tr_blocks & te_blocks
    te_subj = set(meta.loc[te, "subject"])
    tr_subj = set(meta.loc[tr, "subject"])
    if "stimulus" in meta.columns:
        te_stim = set(meta.loc[te, "stimulus"])
        seen_stim = len(te_stim & set(meta.loc[tr, "stimulus"]))
        stim = dict(test_stimuli=len(te_stim), test_stimuli_seen_in_train=seen_stim,
                    frac_test_stimuli_seen=seen_stim / max(1, len(te_stim)))
    else:
        stim = dict(test_stimuli=0, test_stimuli_seen_in_train=0, frac_test_stimuli_seen=float("nan"))
    return dict(
        **stim,
        protocol=fold.protocol,
        fold=fold.fold_id,
        test_blocks=len(te_blocks),
        test_blocks_seen_in_train=len(shared_blocks),
        frac_test_blocks_leaked=len(shared_blocks) / max(1, len(te_blocks)),
        test_subjects=len(te_subj),
        test_subjects_seen_in_train=len(te_subj & tr_subj),
    )
