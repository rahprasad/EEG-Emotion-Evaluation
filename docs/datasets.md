# Datasets, labels and loaders

Detail on the third-party copies, class balance and the loader for the official DREAMER file.

## What the third-party copies cost

- FACED copy: 24 of the 28 clips (no neutral clips, so 8 emotions, not 9), and
  no artifact rejection. One person has a dead electrode in every window and
  was kept. Settings (30 s tail, 4 s windows, 1 to 45 Hz) were fixed before
  any result.
- DREAMER copy: labels arrive as high or low; the 1 to 5 ratings are absent,
  so the threshold cannot be checked or moved. The copy does not record which
  clip a window came from. `dreamer_hf.py` recovers the 18 clips from the
  points where the labels change across people, and checks the result on the
  signal. Clip durations were not checked against the paper's table.
  Presentation order is unknown, so `within_subject` is not truly temporal
  there. About 6% of channel-windows have a standard deviation above 100 µV
  and nothing was rejected.

```bash
pip install -e ".[hf]"
python scripts/run_eval.py --dataset faced_hf --valence            # about 70 min, most of it riemann's stimulus pair
python scripts/run_eval.py --dataset faced_hf
python scripts/run_eval.py --dataset dreamer_hf --target valence
python scripts/run_eval.py --dataset dreamer_hf --target arousal
```

`data/faced_hf/` holds a snapshot of `braindecode/faced` (3.5 GB).
`data/dreamer_hf/` holds `DREAMERV_X.npy`, `DREAMERV_y.npy`,
`DREAMERV_metadata.npy` and `DREAMERA_y.npy` (2.3 GB). The metadata file is a
pickle; the loader reads the subject ids out of its opcodes and never
unpickles it.

Fitting a model per fold from raw windows would have taken hours at 369 folds.
`evaluate.run` now computes each trial's features once (band log power; one
covariance per trial) and indexes them per fold. Everything that is fitted
(the scaler, the tangent-space reference point, the classifier) still sees
training trials only. `tests/test_feature_cache.py` checks the cached and
uncached paths give identical predictions.

## Class balance and label thresholds

Every run writes `<dataset>_chance.csv` (the majority-class rate of each
split's own test set), `<dataset>_balance.csv`, and appends the class counts to
the summary: trials per class, and the minimum, median and maximum
majority-class rate across subjects. It also writes `<dataset>_balanced.csv`,
the pooled balanced accuracy per model and split, for the case where a
model with no skill lands below the majority rate. Two reasons. Chance is the majority rate,
so the reader should see what it is made of. And on self-report datasets the
labels come from thresholding a rating, so the balance is a choice.

DREAMER is the case in point. Ratings are 1 to 5 and the loader labels a
trial "high" when `score > threshold` (default 3). Move the threshold and the
class balance, the chance level and the task all change. The threshold is a
command-line flag and is printed in the report (`label_note`), so a number
cannot be quoted without it. A missing rating stops the load instead of being
filed under "low". A subject who rated nearly every clip above the
threshold has a per-subject chance far above the pooled one, and the
per-subject spread is there to show that.

## DREAMER loader for the official file (written, not run on real data)

`load_dreamer` reads the single `DREAMER.mat` release: 23 subjects, 18 film
clips, 14 Emotiv channels at 128 Hz, self-rated valence, arousal and dominance.
It band-passes each clip, keeps the last 60 s (the convention for this
dataset), cuts 4 s windows, and records `stimulus` so the stimulus protocols
apply. All windows from one clip share one block, so no protocol other than
`naive_trial` can split a clip across train and test.

The file is distributed on request and I do not have it. The loader is tested
only against files written in the documented layout: a small fixture
(`tests/test_dreamer.py`) and the simulated recording
(`tests/test_dreamer_sim.py`). The DREAMER numbers at the top of the README
come from a different loader, `load_dreamer_hf`, reading a third-party copy.
The `dreamer_sim` tables are a simulation on DREAMER's design.

```bash
python scripts/run_eval.py --dataset dreamer --dreamer-path data/dreamer/DREAMER.mat --target valence --threshold 3
```
