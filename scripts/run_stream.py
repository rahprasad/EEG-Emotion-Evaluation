#!/usr/bin/env python
"""LOSO deployment simulation: train on all subjects but one, stream the
held-out subject as if live, report accuracy and decode latency at P95.

  python scripts/run_stream.py --dataset synthetic --holdout 0
  python scripts/run_stream.py --dataset physionet --subjects 1-20 --holdout 7 --realtime
"""
from __future__ import annotations

import argparse

import numpy as np

from eegeval.data import load_faced, load_physionet_mi, load_synthetic, parse_subjects
from eegeval.models import make_model
from eegeval.stream import StreamSimulator, trials_to_stream


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synthetic", "physionet", "faced"], default="synthetic")
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--faced-root", default="data/faced")
    ap.add_argument("--valence", action="store_true")
    ap.add_argument("--model", default="riemann")
    ap.add_argument("--holdout", type=int, required=True, help="subject id to stream")
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--realtime", action="store_true", help="sleep to emulate wall-clock arrival")
    args = ap.parse_args()

    if args.dataset == "synthetic":
        ds = load_synthetic()
    elif args.dataset == "physionet":
        ds = load_physionet_mi(subjects=parse_subjects(args.subjects))
    else:
        ds = load_faced(args.faced_root, subjects=parse_subjects(args.subjects), coarse_valence=args.valence)

    subj = ds.meta["subject"].to_numpy()
    if args.holdout not in ds.subjects:
        ap.error(f"subject {args.holdout} is not in this dataset ({ds.subjects.min()} to {ds.subjects.max()})")
    tr = np.where(subj != args.holdout)[0]
    te = np.where(subj == args.holdout)[0]

    model = make_model(args.model, ds.sfreq).fit(ds.X[tr], ds.y[tr])
    eeg, labels = trials_to_stream(ds.X[te], ds.y[te], ds.meta.loc[te, "order"].to_numpy())

    sim = StreamSimulator(model, sfreq=ds.sfreq, window_s=args.window, hop_s=args.hop, realtime=args.realtime)
    res = sim.run(eeg, labels)
    print(f"{ds.name} | model={args.model} | holdout subject {args.holdout} (never seen in training)")
    print(res.summary())


if __name__ == "__main__":
    main()
