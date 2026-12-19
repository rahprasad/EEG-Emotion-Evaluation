#!/usr/bin/env python
"""Run every model under every split protocol on one dataset and write reports/.

  python scripts/run_eval.py --dataset synthetic
  python scripts/run_eval.py --dataset synthetic_stim
  python scripts/run_eval.py --dataset physionet --models bandpower riemann eegnet
  python scripts/run_eval.py --dataset faced_hf --valence
  python scripts/run_eval.py --dataset dreamer_hf --target arousal
  python scripts/run_eval.py --dataset dreamer_sim --target valence

Datasets that record which clip each trial came from (synthetic_stim, the
FACED and DREAMER copies, dreamer_sim) also run the joint subject + stimulus
holdout and its control. dreamer_sim is a generated recording on DREAMER's
design, not DREAMER. faced and dreamer read the official releases.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from eegeval.data import (
    DREAMER_TARGETS,
    EEGDataset,
    load_dreamer,
    load_faced,
    load_physionet_mi,
    load_synthetic,
    parse_subjects,
)
from eegeval.dreamer_hf import load_dreamer_hf
from eegeval.dreamer_sim import load_dreamer_sim
from eegeval.evaluate import (
    ALL_PROTOCOLS,
    balance_markdown,
    balanced_accuracy_table,
    balanced_markdown,
    chance_by_protocol,
    class_balance,
    leakage_table,
    markdown_table,
    protocols_for,
    run,
    summarize,
)
from eegeval.faced_hf import load_faced_hf

SYNTHETIC_STIM = dict(n_stimuli=18)   # 6 clips per class, every subject sees all 18 (DREAMER has 18 clips)
DATASETS = ["synthetic", "synthetic_stim", "physionet", "faced", "faced_hf", "dreamer", "dreamer_hf", "dreamer_sim"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default="synthetic")
    ap.add_argument("--subjects", default=None, help="e.g. 1-20 or 1,2,3; default is everyone")
    ap.add_argument("--faced-root", default="data/faced", help="faced: folder of the official sub*.pkl files")
    ap.add_argument("--faced-hf-root", default="data/faced_hf",
                    help="faced_hf: folder holding the Hugging Face dataset braindecode/faced")
    ap.add_argument("--valence", action="store_true",
                    help="faced / faced_hf: valence instead of emotions (faced_hf has no neutral clips, so 2 classes)")
    ap.add_argument("--dreamer-path", default="data/dreamer/DREAMER.mat", help="dreamer: the official file")
    ap.add_argument("--dreamer-hf-root", default="data/dreamer_hf",
                    help="dreamer_hf: folder holding the Monash copy (monster-monash/DREAMERV, DREAMERA)")
    ap.add_argument("--target", choices=sorted(DREAMER_TARGETS), default="valence",
                    help="dreamer / dreamer_hf / dreamer_sim: rating to decode")
    ap.add_argument("--threshold", type=float, default=3.0,
                    help="dreamer / dreamer_sim: rating > threshold is the high class")
    ap.add_argument("--models", nargs="+", default=["bandpower", "riemann"])
    ap.add_argument("--protocols", nargs="+", default=None, choices=list(ALL_PROTOCOLS),
                    help="default: every protocol the dataset supports")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--seed", type=int, default=0, help="synthetic / synthetic_stim / dreamer_sim: generator seed")
    ap.add_argument("--chance-only", action="store_true",
                    help="write <dataset>_chance.csv (per-protocol chance) and stop; fits no model")
    ap.add_argument("--name", default=None, help="override the dataset name used for output files")
    args = ap.parse_args()
    # an option that a dataset would ignore is refused, so a report is never filed under settings it did not use
    if args.dataset == "dreamer_sim" and args.subjects:
        ap.error("--subjects does not apply to dreamer_sim: it always simulates all 23 people, "
                 "and a subset written under the full name would be mistaken for the full run")
    if args.dataset == "dreamer_hf" and args.threshold != ap.get_default("threshold"):
        ap.error("--threshold does not apply to dreamer_hf: that copy ships labels already binarised")
    return args


def load_dataset(args: argparse.Namespace) -> EEGDataset:
    subjects = parse_subjects(args.subjects)
    loaders = {
        "synthetic": lambda: load_synthetic(seed=args.seed),
        "synthetic_stim": lambda: load_synthetic(seed=args.seed, **SYNTHETIC_STIM),
        "physionet": lambda: load_physionet_mi(subjects=subjects),
        "faced": lambda: load_faced(args.faced_root, subjects=subjects, coarse_valence=args.valence),
        "faced_hf": lambda: load_faced_hf(args.faced_hf_root, subjects=subjects, coarse_valence=args.valence),
        "dreamer": lambda: load_dreamer(
            args.dreamer_path, target=args.target, threshold=args.threshold, subjects=subjects),
        "dreamer_hf": lambda: load_dreamer_hf(args.dreamer_hf_root, target=args.target, subjects=subjects),
        "dreamer_sim": lambda: load_dreamer_sim(target=args.target, threshold=args.threshold, seed=args.seed),
    }
    return loaders[args.dataset]()


def plot_confusions(confs: dict, models: list[str], protocols: list[str], class_names: list[str], path: Path) -> None:
    """One row-normalised confusion matrix per model and protocol."""
    fig = Figure(figsize=(3.2 * len(protocols), 3.0 * len(models)))      # no pyplot, so no display is needed
    axes = fig.subplots(len(models), len(protocols), squeeze=False)
    ticks = range(len(class_names))
    for (i, model), (j, protocol) in product(enumerate(models), enumerate(protocols)):
        cm = confs[(model, protocol)].astype(float)
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        ax = axes[i, j]
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(f"{model} / {protocol}", fontsize=9)
        ax.set_xticks(ticks, class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(ticks, class_names, fontsize=7)
        for (a, b), value in np.ndenumerate(cm):
            ax.text(b, a, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if value > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    args = parse_args()
    ds = load_dataset(args)
    protocols = args.protocols or protocols_for(ds)
    name = args.name or ds.name
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    print(ds.summary())

    chance = chance_by_protocol(ds, protocols)
    chance.to_csv(out / f"{name}_chance.csv", index=False)
    if args.chance_only:
        print(chance.to_string(index=False))
        return

    folds, confs = run(ds, args.models, protocols)
    summary, leak = summarize(folds, ds), leakage_table(folds)
    balance, balanced = class_balance(ds), balanced_accuracy_table(confs)
    folds.to_csv(out / f"{name}_folds.csv", index=False)
    summary.to_csv(out / f"{name}_summary.csv")
    leak.to_csv(out / f"{name}_leakage.csv")
    balance.to_csv(out / f"{name}_balance.csv", index=False)
    balanced.to_csv(out / f"{name}_balanced.csv")
    md = "\n\n".join([markdown_table(summary, leak), balanced_markdown(balanced, len(ds.class_names)),
                      balance_markdown(balance, ds.label_note)])
    (out / f"{name}_summary.md").write_text(md + "\n")
    print("\n" + md)
    plot_confusions(confs, args.models, protocols, ds.class_names, out / f"{name}_confusions.png")


if __name__ == "__main__":
    main()
