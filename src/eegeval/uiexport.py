"""Turn reports/ into the JSON the report UI reads.

The UI is static: it draws whatever is in ``ui/data/report.json`` and never
computes a result itself. Everything here is a pure function of files that the
evaluation already wrote, so a number in the browser is always a number from
``reports/``. Scalp maps and the stream replay need the raw EEG and live in
``topo.py``.
"""
from __future__ import annotations

import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_synthetic
from .evaluate import ALL_PROTOCOLS
from .splits import iter_protocol

MODEL_LABELS = {
    "bandpower": "Band power + logistic regression",
    "riemann": "Riemannian tangent space + logistic regression",
    "eegnet": "EEGNet (30 epochs, untuned)",
}
MODEL_SHORT = {"bandpower": "Band power", "riemann": "Riemannian", "eegnet": "EEGNet"}
# Where each model came from. None was designed or tuned for this report.
MODEL_SOURCE = {
    "bandpower": "Signal strength in five frequency bands at each electrode, then logistic regression. "
                 "The standard hand-made feature in emotion EEG papers, written here with SciPy and scikit-learn.",
    "riemann": "Each slice becomes a table of how the electrodes move together, then logistic regression. "
               "A strong classical baseline, taken from the pyRiemann library.",
    "eegnet": "A small neural network designed for EEG (Lawhern and colleagues, 2018), taken from the "
              "braindecode library and trained for 30 passes.",
}

# Scores other people published on the two emotion recordings. These are the
# "given" the page starts from. They are not results of this repository, and
# no run here repeats their features, classifier or preprocessing.
# ``open`` names the shortcuts that exam leaves open, in the page's words.
DREAMER_EXAM = ("Described by its authors as participant-wise. "
                "The exact study and exam piles were not confirmed here.")
PUBLISHED = [
    dict(
        id="faced", recording="FACED",
        source="Chen and colleagues, Scientific Data, 2023", url="https://doi.org/10.1038/s41597-023-02650-w",
        method="Differential entropy per second of signal, then a support vector machine.",
        checked="read in the paper",
        figures=[
            dict(task="Positive or negative", value=0.788, approximate=False,
                 exam="One person at a time. 90% of every clip studied, the other 10% of the same clip on the exam.",
                 open="same viewing, same person, same clip"),
            dict(task="Positive or negative", value=0.693, approximate=False,
                 exam="New people on the exam, in ten groups. Everyone watched the same clips.",
                 open="same clip"),
            dict(task="Nine emotions", value=0.511, approximate=False,
                 exam="One person at a time. 90% of every clip studied, the other 10% of the same clip on the exam.",
                 open="same viewing, same person, same clip"),
            dict(task="Nine emotions", value=0.352, approximate=False,
                 exam="New people on the exam, in ten groups. Everyone watched the same clips.",
                 open="same clip"),
        ],
        not_a_rerun="The copy run here has 8 emotions, not 9 (no neutral clips), 4 second slices, not 1 second, "
                    "and no artifact removal. The models are different too.",
    ),
    dict(
        id="dreamer", recording="DREAMER",
        source="Katsigiannis and Ramzan, IEEE Journal of Biomedical and Health Informatics, 2018",
        url="https://doi.org/10.1109/JBHI.2017.2688239",
        method="Signal strength in frequency bands, then a support vector machine.",
        checked="as quoted by later papers",
        figures=[
            dict(task="High or low valence", value=0.62, approximate=True,
                 exam=DREAMER_EXAM,
                 open="not confirmed"),
            dict(task="High or low arousal", value=0.62, approximate=True,
                 exam=DREAMER_EXAM,
                 open="not confirmed"),
        ],
        not_a_rerun="The paper could not be opened while writing this, so the figure is the one later papers quote, "
                    "rounded. The copy run here ships labels already cut into high and low.",
    ),
]

PROTOCOL_INFO = {
    "naive_trial": dict(
        label="Naive trial split", short="naive",
        held_out="A random 20% of trials.",
        answers="Nothing useful. It is here so its inflation can be measured.",
        guard="Skips the leakage guard on purpose and is flagged as leaky.",
    ),
    "block_kfold": dict(
        label="Block k-fold", short="block",
        held_out="A random 20% of whole blocks. Every person is still on both sides.",
        answers="How much of the naive number was block memorisation?",
        guard="No block may sit on both sides.",
    ),
    "within_subject": dict(
        label="Within subject", short="within",
        held_out="Each person's last blocks, per class. One model per person.",
        answers="Can we decode this person after calibrating on them?",
        guard="No block on both sides, and train must contain every test class.",
    ),
    "loso": dict(
        label="Leave one subject out", short="LOSO",
        held_out="One whole person.",
        answers="Does it work on someone it has never seen?",
        guard="No person and no block may sit on both sides.",
    ),
    "loso_stimulus_seen": dict(
        label="Subject held out, stimuli seen", short="stim seen",
        held_out="One person on one third of the clips. Train drops a different third.",
        answers="The control: same test trials and train size as the row below, clips seen.",
        guard="No person and no block may sit on both sides.",
    ),
    "loso_stimulus": dict(
        label="Subject and stimulus held out", short="stim out",
        held_out="One person on one third of the clips. Train never sees those clips.",
        answers="Does it work on a new person watching something new?",
        guard="No person, block or stimulus may sit on both sides.",
    ),
}

DATASET_INFO = {
    "physionet_mi": dict(
        title="PhysioNet motor imagery", kind="real", role="Control case",
        blurb="Imagined left or right fist, 64 electrodes. Neither the person nor the "
              "recording run predicts the label, so leakage has nothing to exploit.",
    ),
    "physionet_mi_20subj": dict(
        title="PhysioNet, first 20 subjects", kind="real", role="Earlier, smaller run",
        secondary=True,     # kept for comparison; left out of the summary on the page
        blurb="The same task on the first 20 people, kept for comparison with the full run.",
    ),
    "synthetic": dict(
        title="Synthetic, block structure", kind="synthetic", role="Where leakage should matter",
        blurb="Generated data with one class per block, a different head per person and "
              "per-block drift. The gap is built in; this checks that the harness finds it.",
    ),
    "synthetic_stim": dict(
        title="Synthetic, shared stimuli", kind="synthetic", role="Tests the stimulus holdout",
        blurb="Generated data where everyone watches the same 18 clips and each clip leaves "
              "its own trace in the signal. The stimulus leak is built in.",
    ),
    "dreamer_sim_valence": dict(
        title="DREAMER design, valence", kind="simulated", role="Rehearsal for the real file",
        blurb="A generated recording on DREAMER's published design: 23 people, 18 film clips, "
              "14 electrodes at 128 Hz, a 1 to 5 self-rating per clip. Every sample and every "
              "rating is simulated, and it runs through the same loader code the real file will. "
              "A weak signal that follows each person's own valence rating is planted, next to "
              "person, clip-viewing and clip signatures.",
    ),
    "dreamer_sim_arousal": dict(
        title="DREAMER design, arousal", kind="simulated", role="Null control",
        blurb="The same simulated recording, labelled by the arousal rating instead. Nothing in "
              "the signal follows arousal, so there is no arousal signal to decode. A score above "
              "chance here comes from recognising the clip, the person or the clip viewing. Only "
              "the last split, new person on new clips, leaves none of those to use.",
    ),
    "faced_hf_valence": dict(
        title="FACED, valence", kind="real_copy", role="Real emotion data",
        blurb="123 people watching 24 film clips, 26 electrodes. This is the copy braindecode "
              "published on Hugging Face, not the official release: it has no neutral clips and no "
              "artifact removal. The label is the clip's intended valence, negative or positive, "
              "and it is the same for everyone who watched that clip. Last 30 seconds of each clip.",
    ),
    "faced_hf": dict(
        title="FACED, 8 emotions", kind="real_copy", role="Real emotion data",
        blurb="The same recordings from the braindecode copy, not the official release, labelled by "
              "the clip's intended emotion: anger, disgust, fear, sadness, amusement, inspiration, "
              "joy or tenderness. Three clips per emotion, so the stimulus holdout tests on one "
              "clip of each emotion and trains on the other two.",
    ),
    "dreamer_hf_valence": dict(
        title="DREAMER, valence", kind="real_copy", role="Real emotion data",
        blurb="23 people, 18 film clips, 14 electrodes at 128 Hz. This is the copy the Monash MONSTER "
              "benchmark published on Hugging Face, not the official release. It ships a high or low "
              "label per person and clip, used as shipped: the 1 to 5 ratings are not in it. It does "
              "not record which clip a window came from, so clips are recovered from window order. "
              "Last 60 seconds of each clip.",
    ),
    "dreamer_hf_arousal": dict(
        title="DREAMER, arousal", kind="real_copy", role="Real emotion data",
        blurb="The same recordings from the Monash copy, not the official release, labelled by the "
              "copy's high or low arousal label. Each person rated each clip themselves, so the same "
              "clip is high for some people and low for others.",
    ),
}

# The guard tests lead; the rest follow alphabetically.
SUITE_ORDER = ["test_splits", "test_stimulus_split", "test_evaluate"]

PENDING = [
    dict(id="faced", title="FACED, official release", kind="real", role="Real emotion data", status="pending",
         blurb="123 people, 9 emotion categories, 28 film clips, with the authors' own cleaning. "
               "Loader written, waiting on dataset access. Not run. The two FACED tabs use a "
               "third-party copy of the same recordings instead."),
    dict(id="dreamer_valence", title="DREAMER, official file", kind="real", role="Real emotion data", status="pending",
         blurb="23 people, 18 film clips, 14 electrodes, self-rated valence and arousal. Released "
               "on request, and the official file is not here, so it has not been run. The loader "
               "for it is tested on files built to the documented layout. The two DREAMER tabs use a "
               "third-party copy of the recordings, and the two \"DREAMER design\" tabs are a simulation."),
]


def _chance_from_markdown(path: Path) -> float | None:
    match = re.search(r"Chance \(majority class\): ([0-9.]+)", path.read_text()) if path.exists() else None
    return float(match.group(1)) if match else None


def _balance_notes(path: Path) -> tuple[str | None, dict | None]:
    """The label rule and the per-person majority-rate spread, as ``run_eval.py`` wrote them."""
    text = path.read_text() if path.exists() else ""
    labels = re.search(r"^Labels: (.+)$", text, flags=re.M)
    spread = re.search(r"Majority-class rate per-subject: min ([0-9.]+), median ([0-9.]+), max ([0-9.]+)", text)
    return (labels.group(1).strip() if labels else None,
            dict(zip(("min", "median", "max"), map(float, spread.groups()))) if spread else None)


def _round(value, digits: int = 4):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), digits)


def headline(summary: pd.DataFrame, models: list[str], protocols: list[str], chance: float | None,
             chance_of: dict[str, float]) -> dict:
    """The summary row the page leads with: the range across models at each stage.

    ``at_guessing`` is true when not one model beat that split's own chance,
    the majority-class rate of its test set. The clip stage comes with its
    size-matched control (``clips_seen``), which is what it is compared to.
    """
    def stage(protocol: str) -> dict | None:
        if protocol not in protocols:
            return None
        values = [float(summary.loc[m, protocol]) for m in models if pd.notna(summary.loc[m, protocol])]
        level = chance_of.get(protocol, chance)
        if not values or level is None:
            return None
        return dict(lo=_round(min(values)), hi=_round(max(values)), chance=_round(level),
                    at_guessing=bool(max(values) <= level))

    column = "inflation_naive_minus_loso"
    gaps = ([float(summary.loc[m, column]) for m in models if pd.notna(summary.loc[m, column])]
            if column in summary.columns else [])
    return dict(
        shuffle=stage("naive_trial"), person=stage("loso"),
        clips_seen=stage("loso_stimulus_seen"), clips=stage("loso_stimulus"),
        overstated=[_round(min(gaps), 6), _round(max(gaps), 6)] if gaps else None,
    )


def dataset_report(reports: Path, name: str) -> dict:
    """One dataset's results, read back from the files ``run_eval.py`` wrote."""
    folds = pd.read_csv(reports / f"{name}_folds.csv")
    summary = pd.read_csv(reports / f"{name}_summary.csv", index_col="model")
    leak = pd.read_csv(reports / f"{name}_leakage.csv", index_col="protocol")
    protocols = [p for p in ALL_PROTOCOLS if p in summary.columns]
    if not {"naive_trial", "loso"} <= set(protocols):
        # the trial and subject counts below are read off these two; without them the page would show zeros
        raise ValueError(f"{name}: the export needs the naive_trial and loso columns, found {protocols}")
    models = [m for m in MODEL_LABELS if m in summary.index] + [m for m in summary.index if m not in MODEL_LABELS]

    first = folds[folds["model"] == folds["model"].iloc[0]]
    balance_path = reports / f"{name}_balance.csv"
    balance = pd.read_csv(balance_path) if balance_path.exists() else None
    summary_md = reports / f"{name}_summary.md"
    chance = float(balance["fraction"].max()) if balance is not None else _chance_from_markdown(summary_md)

    chance_path = reports / f"{name}_chance.csv"
    per_protocol = None
    chance_of: dict[str, float] = {}
    if chance_path.exists():
        rows = pd.read_csv(chance_path).set_index("protocol")
        chance_of = {p: float(rows.loc[p, "chance"]) for p in protocols if p in rows.index}
        per_protocol = {p: dict(chance=_round(rows.loc[p, "chance"]), n_test=int(rows.loc[p, "n_test"]))
                        for p in protocols if p in rows.index}

    balanced_path = reports / f"{name}_balanced.csv"
    balanced = None
    if balanced_path.exists():
        rows = pd.read_csv(balanced_path, index_col="model")
        balanced = {m: {p: _round(rows.loc[m, p]) for p in protocols if p in rows.columns}
                    for m in models if m in rows.index}

    def extra(column):
        # six digits: the page rounds these to a tenth of a point, and rounding twice can move that digit
        return {m: _round(summary.loc[m, column], 6) for m in models} if column in summary.columns else None

    info = DATASET_INFO.get(name, dict(title=name, kind="real", role="", blurb=""))
    label_rule, subject_majority = _balance_notes(reports / f"{name}_summary.md")
    return dict(
        id=name, status="run", **info,
        n_trials=int(first.loc[first["protocol"] == "naive_trial", "n_test"].sum()),
        n_subjects=int((first["protocol"] == "loso").sum()),
        n_classes=None if balance is None else int(len(balance)),
        chance=_round(chance),
        # chance of each protocol's own test set; None for reports written before it was recorded
        chance_by_protocol=per_protocol,
        models=[dict(id=m, label=MODEL_LABELS.get(m, m), short=MODEL_SHORT.get(m, m)) for m in models],
        protocols=protocols,
        accuracy={m: {p: _round(summary.loc[m, p]) for p in protocols} for m in models},
        headline=headline(summary, models, protocols, chance, chance_of),
        # mean per-class recall, pooled; None for reports written before it was recorded
        balanced_accuracy=balanced,
        inflation=extra("inflation_naive_minus_loso"),
        stimulus_leak=extra("stimulus_leak_seen_minus_held_out"),
        leakage={p: dict(blocks=_round(leak.loc[p, "test_blocks_seen"], 3),
                         subjects=_round(leak.loc[p, "test_subjects_seen"], 3),
                         stimuli=_round(leak.loc[p, "test_stimuli_seen"], 3) if "test_stimuli_seen" in leak else None)
                 for p in protocols},
        folds={m: {p: [dict(id=r.fold, acc=_round(r.acc), n=int(r.n_test))
                       for r in folds[(folds["model"] == m) & (folds["protocol"] == p)].itertuples()]
                   for p in protocols} for m in models},
        balance=None if balance is None else [
            dict(name=r["class"], n=int(r["n"]), fraction=_round(r["fraction"])) for _, r in balance.iterrows()],
        # how labels were derived, and the lowest / median / highest majority-class share per person
        label_rule=label_rule,
        subject_majority=subject_majority,
    )


def available_datasets(reports: Path) -> list[str]:
    """Datasets with a complete set of report files, known ones first."""
    found = sorted(p.name[: -len("_folds.csv")] for p in reports.glob("*_folds.csv"))
    complete = [n for n in found if (reports / f"{n}_summary.csv").exists() and (reports / f"{n}_leakage.csv").exists()]
    return [n for n in DATASET_INFO if n in complete] + [n for n in complete if n not in DATASET_INFO]


def split_diagram(n_subjects: int = 6, n_stimuli: int = 6, trials_per_block: int = 4, seed: int = 7) -> dict:
    """Which trials each protocol trains and tests on, for a dataset small enough to draw.

    Built by running the real ``iter_protocol`` (guards included) on a small
    shared-stimulus dataset, so the picture cannot drift from the code. Each
    fold is one string with a character per trial: ``r`` train, ``e`` test,
    ``u`` used by neither.
    """
    ds = load_synthetic(n_subjects=n_subjects, n_stimuli=n_stimuli, trials_per_block=trials_per_block,
                        n_channels=4, trial_seconds=0.25, seed=seed)
    meta = ds.meta
    trials = [dict(subject=int(r.subject), stimulus=int(r.stimulus), position=int(r.block), label=int(y))
              for r, y in zip(meta.itertuples(), ds.y)]
    protocols = {}
    for name in ALL_PROTOCOLS:
        kwargs = dict(n_stimulus_folds=2) if name.startswith("loso_stimulus") else {}
        folds = []
        for fold in iter_protocol(ds, name, **kwargs):
            status = np.full(ds.n_trials, "u")
            status[fold.train_idx] = "r"
            status[fold.test_idx] = "e"
            folds.append(dict(id=fold.fold_id, status="".join(status)))
        protocols[name] = folds
    return dict(n_subjects=n_subjects, n_stimuli=n_stimuli, trials_per_block=trials_per_block,
                class_names=ds.class_names, trials=trials, protocols=protocols)


def _docstrings(test_file: Path) -> tuple[str, dict[str, str]]:
    tree = ast.parse(test_file.read_text())
    docs = {n.name: (ast.get_docstring(n) or "") for n in tree.body if isinstance(n, ast.FunctionDef)}
    return ast.get_docstring(tree) or "", docs


def collect_tests(junit_xml: Path, tests_dir: Path) -> dict:
    """Pytest results from a junit file, joined to each test's docstring."""
    suites = {}
    totals = dict(passed=0, failed=0, skipped=0)
    for case in ET.parse(junit_xml).getroot().iter("testcase"):
        module = case.get("classname", "").split(".")[-1]
        outcome = "failed" if case.find("failure") is not None or case.find("error") is not None else (
            "skipped" if case.find("skipped") is not None else "passed")
        totals[outcome] += 1
        if module not in suites:
            path = tests_dir / f"{module}.py"
            about, docs = _docstrings(path) if path.exists() else ("", {})
            suites[module] = dict(file=f"tests/{module}.py", about=about.split("\n\n")[0].replace("\n", " "),
                                  docs=docs, tests=[])
        name = case.get("name", "")
        doc = suites[module]["docs"].get(name.split("[")[0], "")
        suites[module]["tests"].append(dict(
            name=name, outcome=outcome, seconds=_round(float(case.get("time", 0)), 3),
            about=" ".join(doc.split("\n\n")[0].split())))
    ordered = sorted(suites, key=lambda m: (SUITE_ORDER.index(m) if m in SUITE_ORDER else len(SUITE_ORDER), m))
    return dict(totals=totals, suites=[{k: v for k, v in suites[m].items() if k != "docs"} for m in ordered])


def build_report(reports: Path, junit_xml: Path | None, tests_dir: Path, generated: str) -> dict:
    datasets = [dataset_report(reports, n) for n in available_datasets(reports)]
    run_ids = {d["id"] for d in datasets}
    return dict(
        generated=generated,
        datasets=datasets + [p for p in PENDING if p["id"] not in run_ids],
        models=[dict(id=m, label=MODEL_LABELS[m], short=MODEL_SHORT[m], source=MODEL_SOURCE[m])
                for m in MODEL_LABELS if any(m == used["id"] for d in datasets for used in d["models"])],
        published=PUBLISHED,
        protocols=PROTOCOL_INFO,
        protocol_order=list(ALL_PROTOCOLS),
        splits=split_diagram(),
        tests=collect_tests(junit_xml, tests_dir) if junit_xml else None,
    )
