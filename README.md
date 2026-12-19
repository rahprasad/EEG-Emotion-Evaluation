# EEG affect decoding with an honest evaluation harness

Most published EEG emotion-recognition numbers are inflated by the split. Shuffle
trials and k-fold, and the classifier learns which *video clip* or which *person*
a window came from, not which emotion. This repo measures that inflation directly
by running the same model under protocols of increasing strictness, with
leakage guards that fail loudly instead of warning.

A foundation model of emotion has to generalize to a person it has never seen.
Only the subject-held-out protocols answer whether it does.

What is here:

- **Six train/test protocols** in `src/eegeval/splits.py`, from a random shuffle
  to "a new person watching clips nobody in training watched". Every fold goes
  through guards that raise on leakage. See [The protocols](#the-protocols).
- **Results** on real emotion recordings (third-party copies of FACED and
  DREAMER), on PhysioNet motor imagery as the negative control, and on generated
  data where the size of each leak is planted.
- **A training benchmark** for the one neural model. It caught a silent GPU
  fault that had left that model at chance. See
  [Measuring the network](#measuring-the-network).
- **A report page** in `ui/` (scalp maps, a split explorer, every table below),
  built from the same output files. See [docs/report-ui.md](docs/report-ui.md).
- **Tests, lint and CI**: `make test`, `make lint`, `.github/workflows/ci.yml`.

## Results

### Real emotion recordings (third-party copies of FACED and DREAMER)

Both official releases need an access request and are not here. Two public
repackagings on Hugging Face are: `braindecode/faced` and Monash's MONSTER
copies of DREAMER (`monster-monash/DREAMERV`, `DREAMERA`). These are real
recordings, but they are **not the official files**, and each copy loses
something (listed in [docs/datasets.md](docs/datasets.md) and under "What this
does not claim"). Two models,
no tuning, one run each. Chance is the majority-class rate of each split's own
test set.

**FACED copy**: 123 people, 24 clips, 26 channels at 200 Hz, last 30 s of each
clip cut into 4 s windows, 20,664 trials. The label is the emotion the clip was
chosen to elicit, the same for everyone who watched it. Classes are exactly
balanced. LOSO is 123 folds; each stimulus protocol is 369.

Valence, 2 classes (chance 0.500):

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation (naive − loso) | stimulus leak (seen − held out) |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.575 | 0.551 | 0.600 | 0.556 | 0.564 | 0.522 | +0.019 | +0.042 |
| riemann   | 0.605 | 0.558 | 0.623 | 0.551 | 0.551 | 0.527 | +0.055 | +0.024 |

Eight emotions (chance 0.125):

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation (naive − loso) | stimulus leak (seen − held out) |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.232 | 0.180 | 0.194 | 0.209 | 0.221 | 0.166 | +0.023 | +0.055 |
| riemann   | 0.229 | 0.139 | 0.189 | 0.189 | 0.194 | 0.145 | +0.040 | +0.049 |

**DREAMER copy**: 23 people, 18 clips, 14 channels at 128 Hz, last 60 s of each
clip cut into 4 s windows, 6,210 trials. The label is each person's own rating,
shipped already cut into high and low. LOSO is 23 folds; each stimulus protocol
is 69.

Valence (chance 0.606; `within_subject` 0.583):

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation (naive − loso) | stimulus leak (seen − held out) |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.640 | 0.568 | 0.552 | 0.600 | 0.588 | 0.586 | +0.040 | +0.001 |
| riemann   | 0.668 | 0.582 | 0.570 | 0.575 | 0.570 | 0.556 | +0.093 | +0.014 |
| balanced accuracy, bandpower | 0.591 | 0.520 | 0.507 | 0.553 | 0.547 | 0.545 | | |
| balanced accuracy, riemann   | 0.629 | 0.539 | 0.530 | 0.533 | 0.534 | 0.519 | | |

Arousal (chance 0.563; `within_subject` 0.544):

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation (naive − loso) | stimulus leak (seen − held out) |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.633 | 0.564 | 0.614 | 0.510 | 0.511 | 0.483 | +0.123 | +0.027 |
| riemann   | 0.651 | 0.561 | 0.608 | 0.494 | 0.488 | 0.503 | +0.157 | −0.015 |
| balanced accuracy, bandpower | 0.613 | 0.545 | 0.603 | 0.496 | 0.499 | 0.472 | | |
| balanced accuracy, riemann   | 0.639 | 0.548 | 0.590 | 0.487 | 0.482 | 0.498 | | |

All six protocols passed both guards on all four runs. No fold was refused.

What these show:

- **On DREAMER only the naive split beats chance.** With the person held out,
  accuracy is at or below the majority rate for both targets and balanced
  accuracy is within a few points of 0.5. The naive number overstates
  held-out accuracy by 4 to 16 points.
- **On DREAMER the stimulus leak is not measurable.** It ranges from −1.5 to
  +2.7 points, on models that are already at chance. There is nothing left
  for a clip shortcut to add.
- **On FACED a small margin survives a new person** (0.55 against 0.50; 0.19
  to 0.21 against 0.125), and **taking the test clips out of training costs 2
  to 6 points of it**. This is the first measurement of the stimulus leak on
  real recordings in this repo. With person and clips both held out the models
  sit 2 to 4 points above chance.
- **On FACED `block_kfold` scores below `loso`** on the eight-emotion task
  (0.139 against 0.189 for riemann). A likely reason, not checked: with the
  person in training and the viewing held out, the rest of that person's
  trials carry other clips' labels, so recognising the person pulls the answer
  away from the right one.
- **This does not reproduce the published FACED baseline.** Chen and
  colleagues (2023) report 69.3% for cross-subject binary classification with
  differential entropy and an SVM on 1 s samples of the artifact-cleaned
  release. The comparable column here is `loso` at 0.55. The models, the
  window, the preprocessing and the copy all differ, so the gap between the
  two is not evidence about their number. The claim here is the drop inside
  these runs.

What each copy loses, the download sizes and the run commands are in
[docs/datasets.md](docs/datasets.md).

### PhysioNet motor imagery, all 109 subjects (real data)

Imagined left vs right hand, runs 4/8/12, 64 channels, 4–40 Hz, 0.5–2.5 s
epochs at 128 Hz. 4918 trials, chance = 0.504. No tuning; every model runs
with defaults under every protocol. LOSO is 109 folds.

| model | naive_trial | block_kfold | within_subject | loso | inflation (naive − loso) |
|---|---|---|---|---|---|
| bandpower (DE features + logreg) | 0.598 | 0.598 | 0.568 | 0.588 | +0.010 |
| riemann (tangent space + logreg)  | 0.582 | 0.589 | 0.626 | 0.569 | +0.013 |
| eegnet (braindecode, 30 passes)    | 0.718 | 0.728 | 0.520 | 0.704 | +0.014 |
| chance (that split's test set)     | 0.504 | 0.504 | 0.503 | 0.504 | |

The EEGNet row was rerun after the GPU fault described in
[Measuring the network](#measuring-the-network) was found. The earlier row
(0.50 to 0.52 everywhere) was produced by that fault. The two classical rows did
not change; they never ran on the GPU.

The 20-subject run (`reports/physionet_mi_20subj_*`) shows no inflation either
for the classical models (within 1.2 points). EEGNet there scores 0.540 shuffled
and 0.583 on a new person, so its "inflation" is −4.3 points: with 900 trials,
the shuffled folds train on 720 and LOSO on 855, and a network short of data
gains more from the extra trials than it loses from not seeing the person.

| protocol | test blocks seen in train | test subjects seen in train |
|---|---|---|
| naive_trial | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 |
| within_subject | 0.00 | 1.00 |
| loso | 0.00 | 0.00 |

![confusion matrices](reports/physionet_mi_confusions.png)

This is the control case, and it is the reason the leakage table exists next
to the accuracy table. The naive split leaks exactly as hard here as anywhere
else: every test block and every test subject was in training. It does not
inflate the number, because on balanced motor imagery neither block identity
nor subject identity is correlated with the label. There is nothing for the
classifier to memorise that would help it. Leakage inflates accuracy only
when the leaked identity is confounded with the class, which is precisely the
situation in emotion datasets: one clip is one emotion, so block identity *is*
the label, and a person's mood and recording order ride along with subject
identity. The synthetic result below has that structure. PhysioNet does not,
and the harness says so instead of manufacturing a gap.

The classical numbers are low because those baselines are deliberately
untuned (broadband features, all 64 channels, no CSP). EEGNet learns its own
filters and reaches 0.70 on a new person. Its `within_subject` score is 0.52:
one person's earlier runs are about 30 trials, too few to train a network from
scratch, which is why that column is a different question and not a point on
the inflation axis. I have not benchmarked any of these against published
numbers for this dataset.

### Controls with a known answer

Before the harness was pointed at real recordings it was run on three generated
datasets where each leak is planted, so its output could be checked against a
known answer. Tables and discussion are in [docs/controls.md](docs/controls.md).

| dataset | what is planted | what the harness reports |
|---|---|---|
| `synthetic`: 12 people, 3 classes | one class per block, and a per-person signal | bandpower 0.792 shuffled, 0.560 on a new person (+23.2 points); riemann +15.2 |
| `synthetic_stim`: 18 clips shared by everyone | a clip signature that is the same for every person | bandpower on a new person: 0.685 with the test clips in training, 0.452 without (+23.3 points) |
| `dreamer_sim` arousal: DREAMER's design, generated signal | nothing. No arousal signal exists | shuffled 0.770 / 0.802 against chance 0.650. New person on new clips: balanced accuracy 0.533 / 0.521 |

The last row is the null control: a label with no signal behind it scores 12 to
15 points above chance under a shuffled split. `dreamer_sim` is a simulation on
DREAMER's published design, not DREAMER data.

## The protocols

| protocol | what's held out | what it answers | leaks? |
|---|---|---|---|
| `naive_trial` | random 20% of trials | nothing useful | yes: blocks and subjects on both sides |
| `block_kfold` | random 20% of (subject, session, block) groups | "how much of the naive number was block memorisation?" | subjects on both sides |
| `within_subject` | each subject's **last** blocks in acquisition order, per class | "can we decode this person after calibrating on them?" | no |
| `loso` | one whole subject | "does this transfer to someone new?" | stimuli on both sides, when subjects share stimuli |
| `loso_stimulus_seen` | one subject, on one third of the clips; a different third dropped from train | control for the row below | stimuli on both sides, by design |
| `loso_stimulus` | one subject, on one third of the clips; those clips dropped from train for everyone | "does this transfer to a new person watching something new?" | no |

The last two are a matched pair and refuse to run unmatched. They raise
`ProtocolError` if there is no `stimulus` column, if fewer than 2 stimulus
folds are asked for, if a subject has no trials on a stimulus fold, or if the
two would train on different numbers of trials (a fold count that does not
divide the number of clips does that). A silent mismatch would turn "seen
minus held out" into a mix of the leak and a training-size difference.
`run_eval.py` adds them automatically when the dataset has it (`synthetic_stim`,
DREAMER). PhysioNet and the plain synthetic set do not.

`naive_trial` is included so its number can be measured against the others.
It is the split most tutorial repos use, and `iter_protocol` refuses to guard it
because it would fail: the guards are assertions, not warnings, and every
other protocol passes them on every run. `loso_stimulus` runs the guard with
`stimulus_level=True`, which also fails the fold if any clip is on both sides.

```python
from eegeval.splits import assert_no_leakage, assert_train_covers_test_classes
# LeakageError if any (subject, session, block) is on both sides,
# if any subject is (subject_level=True), or if any stimulus is (stimulus_level=True).
# ClassCoverageError if the test set holds a class train never saw.
```

The second guard exists because of a mistake this repo made first. When
blocks are class-pure (one FACED clip is one emotion) and clips are stored in
class order, holding out "the last 25% of blocks" holds out the last one or
two emotions entirely, and the model is asked to predict classes it never
trained on. `within_subject` now holds out the last block of *each class*,
and the guard fails any fold where that invariant breaks.

`tests/test_splits.py` proves the guards fire on the leaky split, fire on the
class-order trap, and pass on the honest protocols. `tests/test_stimulus_split.py`
does the same for the stimulus guard, and carries a regression seed for a
mistake made while building it: with 4 clips per class and 3 stimulus folds
the held-out folds were class-unbalanced, training ran short of whichever
class the test fold over-sampled, and bandpower scored below chance. Use a
fold count that divides the clips per class.

Class balance, label thresholds, what each third-party copy loses, and the
loader for the official DREAMER file are in [docs/datasets.md](docs/datasets.md).

## Real-time deployment check

`scripts/run_stream.py` trains on every subject but one, then replays the
held-out subject as a continuous stream through a sliding-window decoder.
The model has never seen this person. Latency is reported at P95 because the
mean hides the tail and the tail is what a user feels. One untimed warmup
call runs first, as a deployed decoder would at startup, so first-call cost
(kernel compilation, lazy imports) is not reported as steady-state latency.

PhysioNet, trained on 19 subjects, streaming subject 7 with 2 s windows and
0.5 s hop on an M-series laptop:

```
physionet_mi | model=riemann   | holdout subject 7 (never seen in training)
windows=177  acc=0.610  latency p50=1.0ms p95=1.1ms max=1.1ms  realtime_factor=520x
physionet_mi | model=bandpower | holdout subject 7
windows=177  acc=0.571  latency p50=3.0ms p95=3.1ms max=3.3ms  realtime_factor=167x
physionet_mi | model=eegnet    | holdout subject 7  (MPS, after the device check below)
windows=177  acc=0.548  latency p50=0.7ms p95=0.8ms max=1.2ms  realtime_factor=705x
```

All three decode a 2 s window in well under the 500 ms hop. Accuracy on one
streamed subject is a single LOSO fold and should be read as such.

How little one fold means: the report UI replays the same subject 7 through a
Riemannian decoder trained on the other 108 subjects instead of 19. That
decoder answered "left hand" in all 177 windows. Its 0.514 accuracy is the
share of left-hand windows in the stream. The export records the predicted
and true class shares so this cannot hide behind an accuracy figure
(`test_replay_reports_how_one_sided_the_decoder_was`). The likely cause is the
per-subject covariance offset that re-centring is meant to remove. I have not
tested that, and I have not counted how many of the 109 held-out subjects get
a one-sided decoder.

## Measuring the network

`scripts/bench_eegnet.py` answers three questions the accuracy tables cannot:
what a training pass costs on each device, whether the device computes what the
CPU computes, and whether held-out accuracy is still moving when training
stops. It tunes nothing, and its numbers are not in the results tables. Output:
`reports/eegnet_training_physionet_mi.md`.

PhysioNet, 4,918 trials, 64 channels, batch size 64, on an M-series laptop:

| device | seconds per pass | trials per second | gap from the CPU, EEGNet as shipped | gap, as trained here |
|---|---|---|---|---|
| cpu | 21.4 | 230 | 0 | 0 |
| mps (Apple GPU) | 2.4 | 2,064 | 1.6e-02 | 6.0e-08 |

"Gap" is the largest disagreement with the CPU on the same batches with the
same weights. Float round-off is about 1e-6.

**What it found.** The first run of this benchmark showed EEGNet's *training*
loss flat at 0.693 (ln 2) for 100 passes. That is not a model failing to
generalise. It is a model that is not training. The same seed on the CPU
learned. The cause is a fault in the MPS backend of torch 2.14: a grouped
convolution with EEGNet's spatial kernel returns wrong values on 64-channel
input when the batch size is a multiple of 32, and raises nothing. Batch sizes
of 8, 16 and 48 are right, and so are 14, 16 and 26 channels at every batch
size tried, which is why only the PhysioNet numbers were affected.

`src/eegeval/device.py` now makes a device earn its use. Before every fit, real
batches go through the model on the CPU and on the device, forward and
backward, and the outputs and gradients have to agree. When they do not, the
spatial layer is swapped for the same maths written as a matrix product, which
MPS computes correctly and about 9 times faster per pass than the CPU. It is
checked again, and if it still disagrees the model trains on the CPU.
`tests/test_eegnet.py` carries the regression seed.

Earlier versions of this report said EEGNet "did not learn this task at all
under any protocol". That was the fault, not the model. The EEGNet row in the
PhysioNet table is the rerun.

Learning curve, same benchmark: trained on 87 people, scored after every pass
on 22 it never saw (chance 0.500).

| pass | 1 | 10 | 20 | 30 | 50 | 70 | 100 |
|---|---|---|---|---|---|---|---|
| training loss | 0.701 | 0.636 | 0.578 | 0.528 | 0.453 | 0.423 | 0.398 |
| held-out accuracy | 0.498 | 0.616 | 0.673 | 0.689 | 0.720 | 0.744 | 0.745 |

Held-out accuracy is still rising at pass 30, which is where the results table
stops. The setting stays at 30. It was fixed before this curve existed, and
moving it now would be tuning on the people it is tested on. The curve is
reported, not acted on.


## Run it

```bash
pip install -e ".[dev]"            # classical models, tests, lint
pip install -e ".[dev,deep,hf]"    # + EEGNet (torch, braindecode) and the Hugging Face loaders
make test                          # pytest and the UI unit tests
make lint                          # ruff

# generated data: no download
python scripts/run_eval.py --dataset synthetic                      # about 15 s
python scripts/run_eval.py --dataset synthetic_stim                 # adds the two stimulus protocols
python scripts/run_eval.py --dataset dreamer_sim --target arousal   # the null control, about 12 min

# PhysioNet motor imagery: MNE downloads it, no registration. All 109 people unless --subjects is given
python scripts/run_eval.py --dataset physionet --models bandpower riemann eegnet
python scripts/run_stream.py --dataset physionet --subjects 1-20 --holdout 7
python scripts/bench_eegnet.py --dataset physionet                  # training cost, device check, learning curve

# real emotion recordings from the Hugging Face copies (download notes in docs/datasets.md)
python scripts/run_eval.py --dataset faced_hf --valence             # about 70 min
python scripts/run_eval.py --dataset dreamer_hf --target arousal

# the report page
python scripts/export_ui.py && python scripts/serve_ui.py           # http://127.0.0.1:4173
```

Every run writes `reports/<dataset>_summary.md` plus per-fold, leakage, chance,
class-balance and balanced-accuracy CSVs. The official FACED and DREAMER
releases have loaders (`--dataset faced`, `--dataset dreamer`) that are tested
on fixtures only; see [docs/datasets.md](docs/datasets.md).

## What this does not claim

- The synthetic generator is a model of *why* EEG evaluation leaks, not a
  model of EEG. Its numbers show the harness works; they say nothing about
  any real dataset.
- No hyperparameter search. Every model runs with defaults under every
  protocol so the comparison is between protocols, not between tuning effort.
- `within_subject` trains on far less data than the pooled protocols (one
  person's earlier blocks versus everyone's). Its column is a different
  question, not a point on the inflation axis. Only `naive_trial`,
  `block_kfold` and `loso` share a training population.
- On PhysioNet each block (run) contains both classes, so block leakage is
  weak there and the inflation is almost entirely subject leakage. On FACED
  a block is one clip with one emotion, so both leaks are present. The two
  datasets are not expected to show the same decomposition.
- FACED clip→label mapping in `data.py` follows the processed-release order
  used by the FACED reference code and must be verified against the dataset
  README before trusting cross-clip results. The loader also assumes clips
  were presented in array order; if presentation was randomised per subject,
  `order` has to come from the release metadata.
- No cross-subject alignment. The standard fix for the LOSO gap is to
  re-centre each subject's covariance using their own unlabeled data. It is
  deliberately absent so the gap is measured before anything tries to close it.
- Chance is reported as majority-class rate, not 1/k, because the classes
  are not balanced.
- The emotion results come from third-party copies, not the official
  releases. The loaders for the official files (`load_faced`, `load_dreamer`)
  are still tested only on fixtures.
- The emotion runs do not show that EEG carries no emotion signal. They show
  that two untuned classical baselines find little or none that survives a new
  person. EEGNet was not run on the emotion data.
- The published FACED baseline was not reproduced, and nothing here shows a
  published number is wrong. See the note under the FACED tables.
- One run per emotion result, one seed, no confidence intervals. Gaps of 1 to
  3 points between two columns are within what a rerun could move.
- No artifact rejection on either copy, and no subject was excluded.
- DREAMER's clip identity is recovered from label change points, not read
  from the data. If the recovery were wrong, the stimulus columns for DREAMER
  would be wrong with it. The recovered layout is checked on the signal (no
  window straddles a boundary) but not against the paper's clip durations.
- The DREAMER copy's high or low labels are used as shipped. Its card says a
  rating of 3 or higher is high; the official-file loader here uses above 3.
- The published scores shown in the UI are quoted, not rerun. DREAMER's is
  taken from later papers that cite it and is shown as approximate.
- The UI's headline figure for real emotion recordings is FACED valence. That
  was chosen before FACED had been run.
- The `dreamer_sim` tables are a simulation on DREAMER's design. The counts,
  channels, sampling rate and rating scale are DREAMER's. The signal, the
  ratings and every effect size are generated. They show that the pipeline
  runs on self-rated labels and what each split does to a label with no
  signal. They are not a result about DREAMER or about emotion.
- The simulated ratings come from a model I wrote (a mean per target emotion,
  a per-person bias, noise). DREAMER's real rating distribution, and how many
  of its subjects rate nearly everything on one side of the threshold, are
  unknown to this repo.
- The simulation was run at one seed. The gaps in its tables have not been
  checked for stability the way the block-structure benchmark's were.
- Simulated clips are all 65 s, the shortest DREAMER clip, and are "shown" in
  file order to everyone. Real clips run to 393 s and their presentation
  order is unverified.
- The device check certifies that outputs and gradients match the CPU at the
  batch sizes a fit uses, on freshly initialised weights. It is not a proof
  for every shape, and it covers EEGNet only.
- The MPS fault is characterised, not explained: which batch sizes and channel
  counts go wrong was measured on one laptop with torch 2.14.0. Other versions
  and other machines were not tried.
- EEGNet on the GPU is not bit-reproducible. Two runs of the same seed gave
  0.689 and 0.694 held-out accuracy at pass 30.
- EEGNet's 30 passes were fixed before its learning curve existed, and the
  curve shows it is still improving there. Its row is "EEGNet at 30 passes",
  not EEGNet's ceiling. The curve is one seed and one split of people.
- Every EEGNet number on PhysioNet from before the device check was wrong and
  has been replaced. The two classical models never touched the GPU and their
  numbers did not move.
- The stimulus leak on real recordings is small: 2 to 6 points on the FACED
  copy and not measurable on the DREAMER copy. The large leaks in this report
  are the planted ones in the synthetic and simulated data.
- `loso_stimulus` trains on two thirds of the clips. Compare it to
  `loso_stimulus_seen`, never to `loso`.
- The stimulus control is matched on test trials and on training size. It is
  not matched on which clips remain in training, so some of the gap could be
  clip content and not clip identity.
- The stimulus protocols require every subject to have the same number of
  trials on every clip and raise otherwise. DREAMER as documented meets that.
  A dataset with missing clips would need the trials equalised first.
- Chance is per split but pooled over folds. Under leave-one-subject-out each
  person has their own majority rate, so "at or below chance" counts in the
  per-person view use the pooled rate and are approximate.
- DREAMER labels depend on the rating threshold. The default of 3 is a
  convention, not a finding. Results at one threshold do not carry to another.
- The scalp maps are sensor-space and interpolated. They show where on the
  head band power differs between classes. They do not show which brain
  regions, and certainly not which neurons, produced it.
- The class-contrast maps average 109 subjects and are not corrected for
  multiple comparisons across 64 electrodes. They are a sanity check that the
  data contains the textbook effect, not a statistical result.
- The decoder-pattern map comes from one model fit on all subjects. It
  describes the decoder. It is not a held-out result.
- The replay is one subject, chosen before any result was known. It is an
  illustration and its accuracy carries no weight.
- Decode latency in the UI is wall-clock on the laptop that ran the export.

## Layout

```
src/eegeval/
  splits.py       six protocols + leakage and class-coverage guards (the point of the repo)
  evaluate.py     run every (model, protocol); inflation, stimulus leak, chance, class balance
  models.py       band-power logreg, Riemannian logreg, EEGNet (optional)
  device.py       makes a GPU prove it computes what the CPU computes before EEGNet trains on it
  bench.py        EEGNet training cost per device and learning curve on held-out people
  data.py         EEGDataset; synthetic and PhysioNet loaders; loaders for the official FACED and DREAMER files
  faced_hf.py     loader for the braindecode copy of FACED on Hugging Face
  dreamer_hf.py   loader for the Monash copy of DREAMER; recovers clip identity
  dreamer_sim.py  a generated recording on DREAMER's design (rehearsal and null control)
  stream.py       streaming simulator with P95 latency
  topo.py         electrode layout, class-contrast maps, decoder pattern, replay frames
  uiexport.py     reports/ + test results -> the JSON the UI reads
scripts/          run_eval.py, run_stream.py, bench_eegnet.py, export_ui.py, serve_ui.py
tests/            guards must fire on leaky splits and pass on honest ones
reports/          summary tables (tracked); per-fold CSVs and confusion plots (rebuilt, not tracked)
docs/             controls with a known answer, dataset notes, the report page
ui/               static report page (index.html, src/, styles/, data/, tests/)
```
