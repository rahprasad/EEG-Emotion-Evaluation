# CLAUDE.md

## What this is

A portfolio project for an application to Orbit Neurotech (Founding ML Engineer,
non-invasive BCI, foundation models of emotion). The point is not decoder
accuracy. The point is demonstrating that the author understands the central
methodological problem in EEG affect decoding — cross-subject generalization
and evaluation leakage — and builds infrastructure that measures it honestly.

Read `README.md` first. It is written as an evaluation report and should stay
that way: numbers at the top, protocols explained, limitations stated.

## Current state

Environment: `.venv` (Python 3.14) with `.[dev,deep]` installed. Tests green.
PhysioNet has been run on all 109 subjects with all three models (`reports/
physionet_mi_*`; the earlier 20-subject run is kept as `physionet_mi_20subj_*`).
The data cache is `data/physionet/` (gitignored, ~330 EDFs). The official FACED
and DREAMER files are still blocked on access, and `load_faced` / `load_dreamer`
have not touched real data. Third-party copies of both have been run (below).
`.venv` points at the uv-managed CPython 3.14 (the Homebrew one it was built
on was removed). `pytest-cov` is not installed, so coverage is unmeasured.
`load_physionet_mi(subjects=None)` now loads all 109 subjects (it used to load
20, and a 20-subject file was once written under the 109-subject name). Lint is
`ruff check src scripts tests` (config in pyproject.toml); CI is
`.github/workflows/ci.yml`; `make test` runs pytest and the UI tests.
Long secondary README sections live in `docs/` (controls, datasets, report UI).

PhysioNet result: no inflation. Naive and LOSO are within 1.3 points for every
model, because on balanced motor imagery neither block nor subject identity
is confounded with the label. It is the control case; the README explains it.
EEGNet (30 passes): naive 0.718, LOSO 0.704. Its earlier "at chance" row was a
torch 2.14 MPS bug: the grouped spatial conv is wrong at 64 channels when the
batch is a multiple of 32, silently. `src/eegeval/device.py` checks outputs and
gradients against the CPU before every fit and swaps that layer for an einsum
(`SpatialAsMatmul`) or falls back to CPU. `scripts/bench_eegnet.py` writes
`reports/eegnet_training_physionet_mi.md` (cost per device, the device gap, a
100-pass learning curve on 22 held-out people: 0.689 at 30, 0.745 at 100).
Do not raise `n_epochs` because of that curve: it was read off test people.

Real emotion recordings, from Hugging Face copies (`pip install -e ".[hf]"`,
data in gitignored `data/faced_hf/` 3.5 GB and `data/dreamer_hf/` 2.3 GB):

- `faced_hf.py` reads `braindecode/faced` (123 people, 24 of 28 clips, no
  neutral, 8 emotions, 26 ch, 200 Hz). Last 30 s per clip, 4 s windows, 20,664
  trials, exactly balanced. Results, bandpower / riemann: valence naive 0.575 /
  0.605, loso 0.556 / 0.551, stim seen 0.564 / 0.551, stim out 0.522 / 0.527
  (chance 0.500). Eight emotions: naive 0.232 / 0.229, loso 0.209 / 0.189, stim
  seen 0.221 / 0.194, stim out 0.166 / 0.145 (chance 0.125). Stimulus leak 2 to
  6 points: the first real-data measurement of it. About 70 min per target.
- `dreamer_hf.py` reads Monash's MONSTER copy (`DREAMERV`, `DREAMERA`): 23
  people, labels already binary, no clip id. Clips are recovered from label
  change points; metadata is read by walking pickle opcodes, never unpickled.
  6,210 trials. Only the naive split beats chance: valence naive 0.640 / 0.668,
  loso 0.600 / 0.575 (chance 0.606); arousal naive 0.633 / 0.651, loso 0.510 /
  0.494 (chance 0.563). Stimulus leak is noise-level there.
- `evaluate.run` caches per-trial features (`trial_features`, `fit_features`,
  `predict_features` on the two classical models). Fitted steps still see
  train only; `tests/test_feature_cache.py` proves the two paths agree.
- The published FACED baseline (69.3% cross-subject binary) was not reproduced:
  `loso` here is 0.55. Different features, window, preprocessing and copy.
- `uiexport.PUBLISHED` holds scores from the FACED and DREAMER papers for the
  UI's "what was given" step, with `checked` saying whether the paper was read
  (FACED) or the figure is as quoted by later papers (DREAMER, approximate).
  `uiexport.headline` writes the per-dataset summary row the page leads with.
- The UI opens with `#study` (four steps: given, tested, data, result), built
  by `ui/src/sections/study.js`. The hero head is `ui/src/charts/pulseMap.js`:
  electrodes on a dark panel, tweened between replay frames, a ring when an
  electrode passes 2 SD. Still sensor space, and the caption says so.

- `src/eegeval/splits.py` is the core: six protocols, hard guards. The two
  new ones, `loso_stimulus` and `loso_stimulus_seen`, need a `stimulus` meta
  column and exist to measure the stimulus leak that plain LOSO leaves open
  when every subject watches the same clips. They are a matched pair: same
  test trials, same train size, and only `loso_stimulus` drops the test clips
  from training. `stimulus_folds` needs a fold count that divides the clips
  per class, or folds come out class-unbalanced (regression test:
  `test_stimulus_folds_hold_out_equal_clips_per_class`).
- The four original protocols follow.
  `block_kfold` sits between naive and LOSO so the inflation decomposes into a
  block leak and a subject leak. `within_subject` holds out the last block per
  class when blocks are class-pure, and `assert_train_covers_test_classes`
  fails any fold whose test set holds a class train never saw (this was a
  real bug against FACED's clip order; `test_within_subject_survives_faced_clip_order`
  is the regression seed).
- `src/eegeval/data.py`: `load_synthetic` and `load_physionet_mi` verified on
  data. `load_synthetic(n_stimuli=18)` is the `synthetic_stim` benchmark with
  a planted stimulus leak (bandpower: 0.685 with test clips in train, 0.452
  without). `load_dreamer` reads `DREAMER.mat` and is tested only against a
  fixture in the documented layout. `load_faced` is written against the
  documented preprocessed layout and untested; `FACED_CLIP_LABELS` follows the reference-code order (neutral in
  the middle) and still needs verifying against the dataset README.
- `src/eegeval/dreamer_sim.py`: a generated recording on DREAMER's published
  design (23 people, 18 clips, 14 channels, 128 Hz, 1 to 5 ratings), run
  through `data.dreamer_dataset`, the same windowing code `load_dreamer`
  uses. Two runs in `reports/`: `dreamer_sim_valence` (weak planted signal)
  and `dreamer_sim_arousal` (no signal planted, the null control). Arousal
  under a naive split: 0.770 / 0.802 against chance 0.650. With person and
  clips held out: balanced accuracy 0.533 / 0.521. Valence held out: 0.583 /
  0.588 balanced, accuracy under the majority rate. One seed, about 12 min
  per run. `--subjects` is refused for this dataset.
- `evaluate.balanced_accuracy_table` and `<name>_balanced.csv`: pooled
  balanced accuracy per model and split. Needed because a no-skill model on
  unequal classes scores below majority-class chance. The PhysioNet reports
  predate it and have none.
- `src/eegeval/models.py`: all three models run; the two classical ones share
  `_FeatureModel`. EEGNet picks MPS on Apple silicon through `device.place`
  (about 9x faster per pass than CPU) and records `history_` per pass.
- `data.tail_windows` is the one filter / crop / window path for every emotion
  loader. `tests/helpers.py` holds the shared all-protocols and matched-pair checks.
- `src/eegeval/stream.py` warms the model once before timing so first-call
  cost does not pose as tail latency.
- `src/eegeval/evaluate.py` also writes class balance per run (counts, and
  min / median / max majority rate across subjects) and the stimulus-leak
  column.
- `src/eegeval/topo.py` and `src/eegeval/uiexport.py` feed the report UI in
  `ui/`. `scripts/export_ui.py` writes `ui/data/report.json` (from `reports/`
  plus a pytest run) and, with `--topo`, `ui/data/topo.json` (needs
  `data/physionet`, a few minutes). `scripts/serve_ui.py` serves it on
  127.0.0.1:4173. The UI is static: vanilla ES modules, no build, no
  dependencies, CSP `default-src 'self'`, no `innerHTML`. Its unit tests run
  with `cd ui && npm test`. Re-run the export after any change to `reports/`.
- Replay finding worth knowing: subject 7 through the 108-subject Riemannian
  decoder gets "left hand" in all 177 windows (accuracy 0.514 = the left-hand
  share). With 19 training subjects the same person scored 0.610. The export
  carries `predicted_share` so the page states this. How many of the 109
  held-out subjects get a one-sided decoder has not been counted.

## Next steps, in order

1. When official FACED access clears (the copy has been run; this is for the
   9-class release with artifact cleaning): drop the preprocessed `sub*.pkl`
   files into `data/faced/`, verify `FACED_CLIP_LABELS` and the presentation order against
   the dataset README, run with `--valence` first (3-class), then 9-class.
   Expect `within_subject` to be the interesting column there, since FACED
   blocks are class-pure and PhysioNet blocks are not.
2. (The rehearsal on simulated data is done; see `dreamer_sim` above. All six
   protocols passed the guards on self-rated labels.)
   When official DREAMER access clears (request: zenodo.org/records/546113):
   put `DREAMER.mat` in `data/dreamer/`, run `--dataset dreamer --target
   valence`, and check the class-balance block before reading any accuracy.
   It gives the 1 to 5 ratings and the true clip ids the copy lacks, so compare
   its clip layout with the one `dreamer_hf.py` recovered. 18 clips with a thresholded rating will not give equal
   clips per class per subject, so look at per-fold class coverage first.
3. Count one-sided decoders: for each LOSO fold on PhysioNet, record the
   predicted class share. Cheap for bandpower (12 min), 25 min for riemann.
4. Optional, only if time allows: LOSO plus unsupervised per-subject
   re-centering of covariances. It must use only the held-out subject's
   unlabeled data and must still pass every guard. Report it as a separate
   column, not as a replacement for LOSO.

Timing on an M-series laptop, 109 subjects: bandpower LOSO 12 min, riemann
LOSO 25 min, EEGNet LOSO 3 h (MPS). Do not run EEGNet LOSO casually.

## Things to keep true

- Never let a protocol other than `naive_trial` bypass `assert_no_leakage`.
  Every protocol, including `naive_trial`, goes through
  `assert_train_covers_test_classes`.
- Only `naive_trial`, `block_kfold` and `loso` share a training population.
  Do not put `within_subject` on the inflation axis.
- Report majority-class chance, not 1/k, and take it from each protocol's
  own pooled test set (`chance_by_protocol`). `within_subject` tests a subset
  with a different class mix (0.464 against 0.417 on the default synthetic).
- `loso_stimulus` and `loso_stimulus_seen` must stay a matched pair: same
  test trials, same train size. The generator raises `ProtocolError` when
  they are not. Do not turn that into a warning or a skipped fold.
- No hyperparameter search per protocol. If tuning is added, tune once on a
  within-subject validation split and freeze before running LOSO.
- The README's "What this does not claim" section should grow, not shrink.
- Never compare `loso_stimulus` to `loso`. Its control is `loso_stimulus_seen`.
- The UI shows electrodes, not neurons, and says so on the page. Do not add
  source localisation or anything that implies it.
- The UI reads only the exported JSON. Do not hand-edit `ui/data/`, and do
  not put a number in the page that the exporter did not write.
- The replay subject (7) was chosen before results. Do not swap it for one
  that decodes better.
- `dreamer_sim` is a simulation. Never call it DREAMER data, a DREAMER
  result, or "semi-synthetic built from DREAMER": no DREAMER recording has
  been loaded. The UI badge says "simulated on a real design".
- The `dreamer_sim` effect sizes are the synthetic defaults and were fixed
  before the first run. Do not adjust them to reach a target gap. If they
  change, say so in the README and rerun both targets.
- Only valence has signal in `dreamer_sim`. Keep arousal signal-free and its
  clip means uncorrelated with valence, or it stops being a null control.
- The Hugging Face copies are never called the official releases, in the
  README, the UI or a commit message. The UI badge is "real recordings,
  third-party copy".
- Do not say the published FACED or DREAMER numbers are wrong or inflated.
  Nothing here reran them. The claim is the drop inside this repo's own runs.
- The UI's real-emotion headline is FACED valence, chosen before it was run.
  Do not swap it for DREAMER because DREAMER's gap is larger.
- The copies' settings (tail length, window, band, no artifact rejection, no
  exclusions) were fixed before any result. Do not change them to move a number.
- A published score goes on the page only through `uiexport.PUBLISHED`, with
  its source and its `checked` status.
- Don't add a self-supervised pretraining stage. It will be underbaked in the
  time available and invites comparison to LaBraM / CBraMod.

## Author context

Rahul Prasad. CS + Psychology (cognitive science, behavioral neuroscience, HCI)
from Purdue. Builds agent systems and evaluation infrastructure; this project
applies the same instinct — adversarial harnesses, deterministic oracles,
regression seeds from every miss — to neural data. Style preference: plain
language, no em dashes, no filler, state limitations directly.
