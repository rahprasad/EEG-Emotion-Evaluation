# Controls with a known answer

Three generated datasets where the size of each leak is planted, so the harness can be checked against
a known answer before it is pointed at real recordings.

## Synthetic (structure of an emotion dataset)

Synthetic data with the failure structure of real affective EEG: class-pure
blocks, subject-warped class topography, per-subject gain and idle rhythm,
per-block drift. 12 subjects, 3 classes, chance = 0.417.

| model | naive_trial | block_kfold | within_subject | loso | inflation (naive − loso) |
|---|---|---|---|---|---|
| bandpower (DE features + logreg) | 0.792 | 0.643 | 0.790 | 0.560 | **+0.232** |
| riemann (tangent space + logreg)  | 0.577 | 0.464 | 0.705 | 0.424 | **+0.152** |
| chance (that split's test set)    | 0.417 | 0.417 | 0.464 | 0.417 | |

Chance is the majority-class rate of the trials each split actually tests.
Three of the splits test every trial, so they share the dataset rate.
`within_subject` tests only each person's last blocks, one per class, and
that subset has a different class mix: 0.464 here, not 0.417. Earlier
versions of this table scored every column against 0.417.

![confusion matrices](../reports/synthetic_confusions.png)

Over seeds 0 to 7 the naive split overstates leave-one-subject-out accuracy
by 11 to 34 points (bandpower 21 to 34, riemann 11 to 19). Same data, same
model, same code. The only thing that changed
is whether the test set was allowed to contain blocks and subjects the model
had already seen.

The inflation decomposes. `naive_trial`, `block_kfold` and `loso` train on the
same population, so naive − block_kfold is the block leak alone (about 15
points for bandpower here) and block_kfold − loso is the subject leak alone
(about 8 points). `within_subject` is not on that axis: it trains a separate
model per person on that person's earlier blocks, so it answers a different
question and its number is not comparable to the other three. It can exceed
`naive_trial`, as it does for riemann, when a pooled model cannot absorb
between-subject variation that a per-subject model never has to.

## Synthetic with shared stimuli (the stimulus leak)

In an emotion dataset every subject watches the same clips. Leave-one-subject-out
keeps the test person out of training, but the test clips are still there,
watched by everyone else. If a clip leaves its own trace in the signal
(its soundtrack, its cuts, its brightness), a decoder can recognise the clip
and read the label off it. `synthetic_stim` plants that: 12 subjects, 18 clips,
one class per clip, a clip-specific component shared across subjects.
1728 trials, chance = 0.333.

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation (naive − loso) | stimulus leak (seen − held out) |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.838 | 0.752 | 0.726 | 0.642 | 0.685 | 0.452 | +0.196 | **+0.233** |
| riemann   | 0.529 | 0.438 | 0.575 | 0.444 | 0.454 | 0.388 | +0.085 | +0.065 |
| chance (that split's test set) | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | | |

| protocol | test blocks seen | test subjects seen | test stimuli seen |
|---|---|---|---|
| naive_trial | 1.00 | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 | 1.00 |
| within_subject | 0.00 | 1.00 | 0.00 |
| loso | 0.00 | 0.00 | 1.00 |
| loso_stimulus_seen | 0.00 | 0.00 | 1.00 |
| loso_stimulus | 0.00 | 0.00 | 0.00 |

Plain LOSO passes both original guards and still has every test clip in
training. Holding the clips out as well costs bandpower another 23 points.
`loso_stimulus_seen` is the control that makes that number readable: it tests
on exactly the same trials as `loso_stimulus` and trains on the same number of
clips, but the clips it drops from training are a different third, so the test
clips stay in. The difference between the two columns is the stimulus leak
with test set and training size held fixed. Comparing `loso` to `loso_stimulus`
directly would mix the leak with a one-third cut in training data.

The leak is planted, as in the other synthetic set. The size of the gap says
the harness can measure a stimulus leak. It says nothing about how large one
is in FACED or DREAMER.

## DREAMER design, simulated (a rehearsal and a null control)

DREAMER is the first real emotion dataset this harness is meant for. The
official file is released on request and is not here. (This section was written
before the third-party copy in the README was found, and is kept as the rehearsal and
the null control.) Its design is public, so
`dreamer_sim` generates a recording with that design and sends it through the
code the real file will use (`dreamer_dataset`: band-pass, last 60 s of each
clip, 4 s windows, rating thresholded at 3).

Taken from DREAMER: 23 people, 18 film clips (two per target emotion), 14
Emotiv channels at 128 Hz, a 1 to 5 self-rating after every clip, the layout
of `DREAMER.mat`. Generated here: every sample of signal and every rating.
**Nothing in this section is a measurement of DREAMER or of anyone's brain.**

It adds two things the synthetic sets above cannot test.

1. Labels that behave like self-ratings. Two people can disagree about the
   same clip, the classes are unequal (64% low valence), and the largest class
   share runs from 50% to 83% across people.
2. A null control. A weak signal that follows each person's own valence
   rating is planted, next to person, clip-viewing and clip signatures.
   Arousal ratings follow the clip and the person, and nothing in the signal
   follows them. Any arousal score above chance is leakage by construction.

6210 windows per run. Accuracy first, balanced accuracy (mean per-class
recall, 0.500 is no skill) below it.

**Arousal: no signal planted.** Chance = 0.650.

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation (naive − loso) | stimulus leak (seen − held out) |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.770 | 0.699 | 0.646 | 0.657 | 0.672 | 0.592 | +0.113 | +0.080 |
| riemann   | 0.802 | 0.730 | 0.638 | 0.662 | 0.679 | 0.571 | +0.139 | +0.107 |
| chance (that split's test set) | 0.650 | 0.650 | 0.632 | 0.650 | 0.650 | 0.650 | | |
| bandpower, balanced | 0.732 | 0.658 | 0.595 | 0.605 | 0.623 | 0.533 | | |
| riemann, balanced   | 0.771 | 0.694 | 0.586 | 0.622 | 0.646 | 0.521 | | |

**Valence: weak signal planted.** Chance = 0.640.

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation (naive − loso) | stimulus leak (seen − held out) |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.804 | 0.737 | 0.618 | 0.718 | 0.715 | 0.620 | +0.086 | +0.095 |
| riemann   | 0.832 | 0.766 | 0.757 | 0.704 | 0.722 | 0.625 | +0.129 | +0.097 |
| chance (that split's test set) | 0.640 | 0.640 | 0.625 | 0.640 | 0.640 | 0.640 | | |
| bandpower, balanced | 0.777 | 0.705 | 0.591 | 0.690 | 0.691 | 0.583 | | |
| riemann, balanced   | 0.810 | 0.736 | 0.713 | 0.672 | 0.696 | 0.588 | | |

What the two tables say:

- **A naive split decodes a label with nothing behind it.** Arousal scores
  0.770 and 0.802 against a chance of 0.650, 12 and 15 points above chance,
  with no arousal signal in the data. Windows from one clip viewing share a
  label and that viewing's channel gains, and a shuffled split puts them on
  both sides.
- **Leave-one-subject-out is not clean either.** On arousal the matched pair
  drops from 0.672 and 0.679 with the test clips in training to 0.592 and
  0.571 without them. That is 8 and 11 points from recognising the clip, on a
  label the signal knows nothing about.
- **With person and clips both held out the null control shows no skill.**
  Balanced accuracy is 0.533 and 0.521. Accuracy is *below* the majority rate
  (0.59 and 0.57 against 0.65) because a model with no skill does not answer
  "low" every time. This is why balanced accuracy is reported next to chance.
- **The planted valence signal is small.** New person, new clips: balanced
  accuracy 0.583 and 0.588, about 5 to 7 points above the null control's, and
  accuracy still under the majority rate. Plain LOSO reports 0.718 and 0.704
  for the same models, and the matched pair puts 9.5 and 9.7 points of the
  seen-clip score down to the clips.
- **The run itself went through.** All six protocols passed both guards on
  self-rated labels at the default threshold. No fold was refused, and the
  stimulus pair stayed matched (18 clips in 3 folds, 15 windows per clip for
  everyone). `tests/test_dreamer_sim.py` writes the simulation to a `.mat` in
  the documented layout and reads it back through `load_dreamer`.

How to read the sizes: the effect sizes are the block-structure benchmark's
defaults, with 1/f noise scaled to that benchmark's alpha-band level. They
were fixed before the first run and nothing was adjusted afterwards. They are
my choices, not estimates from DREAMER, and so are the rating means, the
per-person bias and the rating noise. This is one seed. At a shorter 16 s
tail the bandpower stimulus leak on arousal was 5 to 11 points over seeds
0 to 2.
