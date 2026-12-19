#!/usr/bin/env python
"""Time EEGNet's training passes and draw its learning curve on held-out people.

    python scripts/bench_eegnet.py --dataset physionet --subjects 1-109 --epochs 100

Writes reports/eegnet_training_<dataset>.md and .csv. A diagnostic: it tunes
nothing and its numbers are not part of the results tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eegeval.bench import learning_curve, training_cost
from eegeval.data import load_physionet_mi, load_synthetic, parse_subjects


def report(cost: list[dict], curve: dict, every: int) -> str:
    history = pd.DataFrame(curve["history"])
    best = history.loc[history["val_acc"].idxmax()]
    cost_rows = "\n".join(
        f"| {r['device']} | {r['seconds_per_epoch']:.2f} | {r['trials_per_second']:,.0f} "
        f"| {r['predict_ms_per_trial']:.1f} | {r['raw_gap']:.1e} | {r['gap']:.1e} | {r['trained_on']} |" for r in cost)
    shown = history[(history["epoch"] % every == 0) | (history["epoch"] == 1)]
    curve_rows = "\n".join(f"| {int(r.epoch)} | {r.loss:.3f} | {r.val_acc:.3f} |" for r in shown.itertuples())
    return f"""# EEGNet training on {curve['dataset']}

Cost of one pass over {cost[0]['n_trials']:,} trials, batch size {cost[0]['batch_size']}:

| device | seconds per pass | trials per second | one prediction (ms) | gap, stock | gap, as trained | trained on |
|---|---|---|---|---|---|---|
{cost_rows}

Gap: the largest disagreement with the CPU on the same batches with the same weights, outputs
(absolute) and gradients (relative). Round-off is about 1e-5. "Stock" is EEGNet as braindecode
builds it; "as trained" is after `eegeval.device.place`, which repairs or refuses a device that
does not reproduce the CPU.

Learning curve: trained on {curve['n_train']:,} trials, scored after every pass on
{curve['n_held_out']:,} trials from {len(curve['held_out_subjects'])} people it never trained on.
Chance on those people is {curve['chance']:.3f}. Device: {curve['device']}.

| pass | training loss | held-out accuracy |
|---|---|---|
{curve_rows}

Best held-out accuracy: {best.val_acc:.3f} at pass {int(best.epoch)}. Training loss went from
{history['loss'].iloc[0]:.3f} to {history['loss'].iloc[-1]:.3f}. The best pass is read off the
held-out people, so it is an upper bound on what early stopping could have
reached, not a result. One seed, one split of people.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["synthetic", "physionet"], default="synthetic")
    ap.add_argument("--subjects", default=None, help="e.g. 1-109 (physionet only)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--cost-epochs", type=int, default=3, help="passes timed per device")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    ds = load_physionet_mi(subjects=parse_subjects(args.subjects)) if args.dataset == "physionet" else load_synthetic()
    print(ds.summary())
    cost = training_cost(ds.X, ds.y, n_epochs=args.cost_epochs)
    curve = learning_curve(ds, n_epochs=args.epochs)

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(curve["history"]).to_csv(out / f"eegnet_training_{ds.name}.csv", index=False)
    text = report(cost, curve, every=max(1, args.epochs // 10))
    (out / f"eegnet_training_{ds.name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
