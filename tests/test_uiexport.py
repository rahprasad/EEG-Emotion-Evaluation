"""The UI draws what this module writes, so the export is checked against the source files."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from eegeval.data import load_synthetic
from eegeval.evaluate import (
    balance_markdown,
    balanced_accuracy_table,
    chance_by_protocol,
    class_balance,
    leakage_table,
    markdown_table,
    protocols_for,
    run,
    summarize,
)
from eegeval.uiexport import (
    PROTOCOL_INFO,
    available_datasets,
    build_report,
    collect_tests,
    dataset_report,
    split_diagram,
)

REPO = Path(__file__).resolve().parents[1]


def _write_reports(out: Path, ds, with_balance=True):
    df, confusions = run(ds, ["bandpower"], protocols_for(ds), verbose=False)
    tbl = summarize(df, ds)
    if with_balance:
        balanced_accuracy_table(confusions).to_csv(out / f"{ds.name}_balanced.csv")
    leak = leakage_table(df)
    df.to_csv(out / f"{ds.name}_folds.csv", index=False)
    tbl.to_csv(out / f"{ds.name}_summary.csv")
    leak.to_csv(out / f"{ds.name}_leakage.csv")
    bal = class_balance(ds)
    if with_balance:
        bal.to_csv(out / f"{ds.name}_balance.csv", index=False)
        chance_by_protocol(ds, protocols_for(ds)).to_csv(out / f"{ds.name}_chance.csv", index=False)
    text = markdown_table(tbl, leak) + "\n\n" + balance_markdown(bal, ds.label_note) + "\n"
    (out / f"{ds.name}_summary.md").write_text(text)
    return df, tbl


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    out = tmp_path_factory.mktemp("reports")
    plain = load_synthetic(n_subjects=5, seed=2)
    stim = load_synthetic(n_subjects=4, n_stimuli=6, trials_per_block=4, seed=2)
    return out, _write_reports(out, plain, with_balance=False), plain, _write_reports(out, stim), stim


def test_balanced_accuracy_is_exported_only_when_it_was_recorded(reports):
    out, _, _, _, stim = reports
    rep = dataset_report(out, "synthetic_stim")
    assert set(rep["balanced_accuracy"]["bandpower"]) == set(rep["protocols"])
    # every stimulus has one class and the classes are equal in size, so the two measures agree
    for p in ("loso", "loso_stimulus"):
        assert rep["balanced_accuracy"]["bandpower"][p] == pytest.approx(rep["accuracy"]["bandpower"][p], abs=1e-3)
    assert dataset_report(out, "synthetic")["balanced_accuracy"] is None


def test_label_rule_and_per_person_balance_come_from_the_summary(reports):
    """The page states how labels were made and how far class balance moves between people."""
    out, _, plain, _, stim = reports
    rep = dataset_report(out, "synthetic_stim")
    assert rep["label_rule"] == stim.label_note
    spread = class_balance(stim).attrs["subject_majority_rate"]
    assert rep["subject_majority"] == pytest.approx(spread, abs=1e-3)
    # a dataset with no recorded label rule exports none, and never an invented one
    assert plain.label_note == "" and dataset_report(out, "synthetic")["label_rule"] is None


def test_dataset_report_matches_the_csvs(reports):
    out, (df, tbl), ds, _, _ = reports
    rep = dataset_report(out, "synthetic")
    assert rep["status"] == "run" and rep["kind"] == "synthetic"
    assert rep["n_trials"] == ds.n_trials and rep["n_subjects"] == 5
    assert rep["protocols"] == ["naive_trial", "block_kfold", "within_subject", "loso"]
    for p in rep["protocols"]:
        assert rep["accuracy"]["bandpower"][p] == pytest.approx(tbl.loc["bandpower", p], abs=1e-4)
    assert rep["inflation"]["bandpower"] == pytest.approx(tbl.loc["bandpower", "inflation_naive_minus_loso"], abs=1e-4)
    assert rep["stimulus_leak"] is None
    assert rep["leakage"]["naive_trial"] == dict(blocks=1.0, subjects=1.0, stimuli=None)
    assert rep["leakage"]["loso"]["subjects"] == 0.0
    loso = rep["folds"]["bandpower"]["loso"]
    assert len(loso) == 5 and sum(f["n"] for f in loso) == ds.n_trials
    # no balance file (reports written before that existed): chance comes from the summary text
    assert rep["balance"] is None
    assert rep["chance"] == pytest.approx(tbl.attrs["chance"], abs=1e-3)


def test_dataset_report_with_stimuli_and_balance(reports):
    out, _, _, (df, tbl), ds = reports
    rep = dataset_report(out, "synthetic_stim")
    assert rep["protocols"][-2:] == ["loso_stimulus_seen", "loso_stimulus"]
    assert rep["stimulus_leak"]["bandpower"] == pytest.approx(
        tbl.loc["bandpower", "stimulus_leak_seen_minus_held_out"], abs=1e-4)
    assert rep["leakage"]["loso"]["stimuli"] == 1.0
    assert rep["leakage"]["loso_stimulus"]["stimuli"] == 0.0
    assert [b["name"] for b in rep["balance"]] == ds.class_names
    assert rep["chance"] == pytest.approx(1 / 3, abs=1e-3) and rep["n_classes"] == 3


def test_available_datasets_needs_all_three_files(reports):
    out = reports[0]
    (out / "half_folds.csv").write_text("model\n")
    assert available_datasets(out) == ["synthetic", "synthetic_stim"]


def test_split_diagram_agrees_with_the_protocols():
    d = split_diagram(n_subjects=4, n_stimuli=6, trials_per_block=2)
    n = len(d["trials"])
    assert n == 4 * 6 * 2
    subject = [t["subject"] for t in d["trials"]]
    stimulus = [t["stimulus"] for t in d["trials"]]
    assert set(d["protocols"]) == set(PROTOCOL_INFO)
    for name, folds in d["protocols"].items():
        assert folds, name
        for fold in folds:
            assert len(fold["status"]) == n and set(fold["status"]) <= set("reu")
    for fold in d["protocols"]["naive_trial"]:
        assert "u" not in fold["status"]
    for fold in d["protocols"]["loso"]:
        tested = {subject[i] for i, c in enumerate(fold["status"]) if c == "e"}
        trained = {subject[i] for i, c in enumerate(fold["status"]) if c == "r"}
        assert len(tested) == 1 and not tested & trained and "u" not in fold["status"]
    for fold in d["protocols"]["loso_stimulus"]:
        te = [i for i, c in enumerate(fold["status"]) if c == "e"]
        tr = [i for i, c in enumerate(fold["status"]) if c == "r"]
        assert not {stimulus[i] for i in te} & {stimulus[i] for i in tr}
        assert not {subject[i] for i in te} & {subject[i] for i in tr}
        assert "u" in fold["status"]


def test_collect_tests_reads_outcomes_and_docstrings(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_demo.py").write_text(
        '"""Demo suite.\n\nMore."""\n\ndef test_ok():\n    """Passes\n    always."""\n\n'
        'def test_bad():\n    assert False\n')
    xml = tmp_path / "junit.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(tests_dir), f"--junitxml={xml}",
                    "-p", "no:cacheprovider"], cwd=tmp_path, capture_output=True, check=False)
    got = collect_tests(xml, tests_dir)
    assert got["totals"] == dict(passed=1, failed=1, skipped=0)
    (suite,) = got["suites"]
    assert suite["file"] == "tests/test_demo.py" and suite["about"] == "Demo suite."
    by_name = {t["name"]: t for t in suite["tests"]}
    assert by_name["test_ok"]["outcome"] == "passed" and by_name["test_ok"]["about"] == "Passes always."
    assert by_name["test_bad"]["outcome"] == "failed"


def test_build_report_is_json_and_lists_pending_datasets(reports):
    out = reports[0]
    rep = build_report(out, None, REPO / "tests", generated="2026-01-01")
    text = json.dumps(rep, allow_nan=False)        # NaN would not be valid JSON for the browser
    assert json.loads(text)["generated"] == "2026-01-01"
    status = {d["id"]: d["status"] for d in rep["datasets"]}
    assert status["synthetic"] == "run" and status["faced"] == "pending" and status["dreamer_valence"] == "pending"
    assert rep["tests"] is None


def test_per_protocol_chance_is_exported_when_recorded(reports):
    """within_subject tests a subset of trials, so its chance is its own."""
    out, _, plain, _, stim = reports
    assert dataset_report(out, "synthetic")["chance_by_protocol"] is None      # older report, no chance file
    rep = dataset_report(out, "synthetic_stim")
    want = chance_by_protocol(stim, protocols_for(stim)).set_index("protocol")
    assert list(rep["chance_by_protocol"]) == rep["protocols"]
    for p, got in rep["chance_by_protocol"].items():
        assert got["chance"] == pytest.approx(want.loc[p, "chance"], abs=1e-4)
        assert got["n_test"] == want.loc[p, "n_test"]
    assert rep["chance_by_protocol"]["within_subject"]["n_test"] < stim.n_trials


def test_the_faced_copy_is_never_presented_as_the_official_release():
    from eegeval.uiexport import DATASET_INFO, PENDING

    for name in ("faced_hf_valence", "faced_hf"):
        info = DATASET_INFO[name]
        assert info["kind"] == "real_copy"
        assert "braindecode" in info["blurb"] and "not the official release" in info["blurb"]
    official = next(p for p in PENDING if p["id"] == "faced")
    assert "official" in official["title"].lower()
    assert official["status"] == "pending"


def test_the_dreamer_copy_is_never_presented_as_the_official_file():
    from eegeval.uiexport import DATASET_INFO, PENDING

    for name in ("dreamer_hf_valence", "dreamer_hf_arousal"):
        info = DATASET_INFO[name]
        assert info["kind"] == "real_copy"
        assert "Monash" in info["blurb"] and "not the official release" in info["blurb"]
    official = next(p for p in PENDING if p["id"] == "dreamer_valence")
    assert "official" in official["title"].lower() and "not been run" in official["blurb"]
    assert official["status"] == "pending"


def test_report_says_where_each_model_came_from(reports):
    """The page presents the models as given, so their source is exported, not typed into the page."""
    rep = build_report(reports[0], None, REPO / "tests", generated="2026-01-01")
    used = {m["id"] for d in rep["datasets"] if d["status"] == "run" for m in d["models"]}
    assert {m["id"] for m in rep["models"]} == used
    for model in rep["models"]:
        assert model["label"] and model["short"] and len(model["source"]) > 20


def test_the_earlier_smaller_run_is_marked_secondary():
    from eegeval.uiexport import DATASET_INFO

    assert DATASET_INFO["physionet_mi_20subj"]["secondary"] is True
    assert not DATASET_INFO["physionet_mi"].get("secondary")


def test_headline_gives_the_range_across_models_and_flags_guessing(reports):
    out, _, plain, _, stim = reports
    head = dataset_report(out, "synthetic")["headline"]
    acc = dataset_report(out, "synthetic")["accuracy"]
    assert head["shuffle"]["lo"] == min(a["naive_trial"] for a in acc.values())
    assert head["shuffle"]["hi"] == max(a["naive_trial"] for a in acc.values())
    assert head["shuffle"]["at_guessing"] is False          # the planted leak is far above chance
    assert head["clips"] is None and head["clips_seen"] is None
    gaps = dataset_report(out, "synthetic")["inflation"].values()
    assert head["overstated"] == [min(gaps), max(gaps)]

    with_clips = dataset_report(out, "synthetic_stim")["headline"]
    assert with_clips["clips"]["lo"] <= with_clips["clips"]["hi"]
    per_split = dataset_report(out, "synthetic_stim")["chance_by_protocol"]
    assert with_clips["clips"]["chance"] == per_split["loso_stimulus"]["chance"]


def test_at_guessing_means_no_model_beat_that_splits_chance():
    import pandas as pd

    from eegeval.uiexport import headline

    summary = pd.DataFrame({"naive_trial": [0.70, 0.64], "loso": [0.60, 0.58]}, index=["bandpower", "riemann"])
    head = headline(summary, ["bandpower", "riemann"], ["naive_trial", "loso"], 0.6, {"loso": 0.6})
    assert head["person"]["at_guessing"] is True             # 0.600 does not beat 0.600
    assert head["shuffle"]["at_guessing"] is False
    assert head["overstated"] is None


def test_published_scores_carry_their_source_and_whether_it_was_read(reports):
    """A score from someone else's paper is only shown with where it came from and how far it was checked."""
    rep = build_report(reports[0], None, REPO / "tests", generated="2026-01-01")
    assert {p["id"] for p in rep["published"]} == {"faced", "dreamer"}
    for entry in rep["published"]:
        assert entry["source"] and entry["url"].startswith("https://doi.org/")
        assert entry["checked"] in {"read in the paper", "as quoted by later papers"}
        assert entry["not_a_rerun"]
        for figure in entry["figures"]:
            assert 0 < figure["value"] < 1 and figure["task"] and figure["exam"] and figure["open"]
    dreamer = next(p for p in rep["published"] if p["id"] == "dreamer")
    assert dreamer["checked"] == "as quoted by later papers"      # the paper itself could not be opened
    assert all(f["approximate"] for f in dreamer["figures"])


def test_headline_ignores_a_model_with_no_gap():
    """One model without an inflation value must not blank the range for the others."""
    import numpy as np
    import pandas as pd

    from eegeval.uiexport import headline

    summary = pd.DataFrame({"naive_trial": [0.7, 0.6], "loso": [0.6, 0.55],
                            "inflation_naive_minus_loso": [np.nan, 0.1]}, index=["bandpower", "riemann"])
    head = headline(summary, ["bandpower", "riemann"], ["naive_trial", "loso"], 0.5, {})
    assert head["overstated"] == [0.1, 0.1]            # NaN first: min() and max() would both return it
