import numpy as np
import pytest

from eegeval.data import load_synthetic
from eegeval.evaluate import (
    PROTOCOL_ORDER,
    STIMULUS_PROTOCOLS,
    balance_markdown,
    balanced_accuracy_table,
    balanced_markdown,
    chance_level,
    class_balance,
    leakage_table,
    markdown_table,
    protocols_for,
    run,
    summarize,
)


def test_protocols_for_adds_stimulus_protocols_only_when_possible():
    assert protocols_for(load_synthetic(n_subjects=3)) == list(PROTOCOL_ORDER)
    assert protocols_for(load_synthetic(n_subjects=3, n_stimuli=6)) == list(PROTOCOL_ORDER) + list(STIMULUS_PROTOCOLS)


def test_class_balance_counts_and_subject_spread():
    d = load_synthetic(n_subjects=6, seed=4)
    bal = class_balance(d)
    assert bal["n"].sum() == d.n_trials
    assert bal["fraction"].sum() == pytest.approx(1.0)
    assert bal["fraction"].max() == pytest.approx(chance_level(d.y))
    assert list(bal["class"]) == d.class_names
    spread = bal.attrs["subject_majority_rate"]
    assert spread["min"] <= spread["median"] <= spread["max"] <= 1.0
    assert spread["min"] >= 1.0 / len(d.class_names)
    md = balance_markdown(bal, label_note="score > 3 is high")
    assert "class_0" in md and "score > 3 is high" in md and "per-subject" in md


def test_summary_reports_the_stimulus_leak_with_a_matched_control():
    d = load_synthetic(n_subjects=6, n_stimuli=12, trials_per_block=4, seed=0)
    df, confs = run(d, ["bandpower"], protocols_for(d), verbose=False)
    tbl = summarize(df, d)
    row = tbl.loc["bandpower"]
    assert row["stimulus_leak_seen_minus_held_out"] == pytest.approx(row["loso_stimulus_seen"] - row["loso_stimulus"])
    assert row["inflation_naive_minus_loso"] == pytest.approx(row["naive_trial"] - row["loso"])
    # the generator plants a stimulus signature, so the control must beat the joint holdout
    assert row["stimulus_leak_seen_minus_held_out"] > 0.05
    lk = leakage_table(df)
    assert lk.loc["loso", "test_stimuli_seen"] == pytest.approx(1.0)
    assert lk.loc["loso_stimulus_seen", "test_stimuli_seen"] == pytest.approx(1.0)
    assert lk.loc["loso_stimulus", "test_stimuli_seen"] == 0.0
    assert lk.loc["loso_stimulus", "test_subjects_seen"] == 0.0
    md = markdown_table(tbl, lk)
    assert "test stimuli seen in train" in md and "loso_stimulus" in md
    assert confs[("bandpower", "loso_stimulus")].sum() == d.n_trials


def test_leakage_table_has_no_stimulus_column_without_stimuli():
    d = load_synthetic(n_subjects=4, seed=1)
    df, _ = run(d, ["bandpower"], ["naive_trial", "loso"], verbose=False)
    lk = leakage_table(df)
    assert "test_stimuli_seen" not in lk.columns
    assert "test stimuli" not in markdown_table(summarize(df, d), lk)


def test_chance_is_reported_for_each_protocols_own_test_set():
    """Review finding: within_subject tests only each person's last blocks, so
    its majority-class rate is not the dataset's. On the default synthetic set
    the dataset rate is 0.417 and the within_subject test set is 0.464."""
    from eegeval.evaluate import chance_by_protocol
    from eegeval.splits import iter_protocol
    d = load_synthetic()
    ch = chance_by_protocol(d, PROTOCOL_ORDER)
    assert list(ch["protocol"]) == list(PROTOCOL_ORDER)
    by = ch.set_index("protocol")
    for p in ("naive_trial", "block_kfold", "loso"):
        assert by.loc[p, "n_test"] == d.n_trials
        assert by.loc[p, "chance"] == pytest.approx(chance_level(d.y))
    y = np.concatenate([d.y[f.test_idx] for f in iter_protocol(d, "within_subject")])
    assert by.loc["within_subject", "n_test"] == len(y) < d.n_trials
    assert by.loc["within_subject", "chance"] == pytest.approx(np.bincount(y).max() / len(y))
    assert by.loc["within_subject", "chance"] == pytest.approx(0.4643, abs=1e-4)
    assert by.loc["within_subject", "chance"] != pytest.approx(chance_level(d.y), abs=1e-3)


def test_summary_markdown_carries_the_per_protocol_chance():
    d = load_synthetic(n_subjects=4, seed=3)
    df, _ = run(d, ["bandpower"], ["naive_trial", "within_subject", "loso"], verbose=False)
    tbl = summarize(df, d)
    assert set(tbl.attrs["chance_by_protocol"]) == {"naive_trial", "within_subject", "loso"}
    md = markdown_table(tbl)
    row = next(line for line in md.splitlines() if line.startswith("| chance"))
    assert f"{tbl.attrs['chance_by_protocol']['within_subject']:.3f}" in row
    assert "Chance (majority class)" in md


def test_balanced_accuracy_separates_no_skill_from_below_chance():
    """A no-skill model on unequal classes: accuracy under the majority rate, balanced accuracy one half."""
    # 80 low, 20 high; the model says "high" half the time whatever the truth
    no_skill = np.array([[40, 40], [10, 10]])
    always_low = np.array([[80, 0], [20, 0]])
    perfect = np.array([[80, 0], [0, 20]])
    tbl = balanced_accuracy_table({("m", "loso"): no_skill, ("m", "naive_trial"): always_low,
                                   ("m", "block_kfold"): perfect})
    assert list(tbl.columns) == ["naive_trial", "block_kfold", "loso"]          # protocol order, not dict order
    assert tbl.loc["m", "loso"] == pytest.approx(0.5)
    assert no_skill.trace() / no_skill.sum() == pytest.approx(0.5)              # accuracy 0.50, chance 0.80
    assert tbl.loc["m", "naive_trial"] == pytest.approx(0.5)                    # accuracy 0.80, still no skill
    assert tbl.loc["m", "block_kfold"] == pytest.approx(1.0)
    md = balanced_markdown(tbl, n_classes=2)
    assert "0.500 is no skill" in md and "| m |" in md


def test_balanced_accuracy_ignores_a_class_absent_from_the_test_set():
    tbl = balanced_accuracy_table({("m", "loso"): np.array([[6, 2], [0, 0]])})
    assert tbl.loc["m", "loso"] == pytest.approx(0.75)


def test_balanced_accuracy_matches_sklearn_on_a_real_run():
    from sklearn.metrics import balanced_accuracy_score

    ds = load_synthetic(n_subjects=4, seed=1)
    _, confusions = run(ds, ["bandpower"], ["loso"], verbose=False)
    cm = confusions[("bandpower", "loso")]
    true = np.repeat(np.arange(len(cm)), cm.sum(axis=1))
    pred = np.concatenate([np.repeat(np.arange(len(cm)), row) for row in cm])
    assert balanced_accuracy_table(confusions).loc["bandpower", "loso"] == pytest.approx(
        balanced_accuracy_score(true, pred))


def test_parse_subjects_reads_ranges_lists_and_nothing():
    from eegeval.data import parse_subjects

    assert parse_subjects("1-4") == [1, 2, 3, 4]
    assert parse_subjects("3,7,9") == [3, 7, 9]
    assert parse_subjects("5") == [5]
    assert parse_subjects(None) is None and parse_subjects("") is None
