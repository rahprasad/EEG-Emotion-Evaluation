| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation_naive_minus_loso | stimulus_leak_seen_minus_held_out |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.575 | 0.551 | 0.600 | 0.556 | 0.564 | 0.522 | 0.019 | 0.042 |
| riemann | 0.605 | 0.558 | 0.623 | 0.551 | 0.551 | 0.527 | 0.055 | 0.024 |
| chance (that split's test set) | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |  |  |

Chance (majority class): 0.500

| protocol | test blocks seen in train | test subjects seen in train | test stimuli seen in train |
|---|---|---|---|
| naive_trial | 1.00 | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 | 1.00 |
| within_subject | 0.00 | 1.00 | 0.00 |
| loso | 0.00 | 0.00 | 1.00 |
| loso_stimulus_seen | 0.00 | 0.00 | 1.00 |
| loso_stimulus | 0.00 | 0.00 | 0.00 |

Balanced accuracy (mean per-class recall; 0.500 is no skill):

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus |
|---|---|---|---|---|---|---|
| bandpower | 0.575 | 0.551 | 0.600 | 0.556 | 0.564 | 0.522 |
| riemann | 0.605 | 0.558 | 0.623 | 0.551 | 0.551 | 0.527 |

| class | trials | fraction |
|---|---|---|
| negative | 10332 | 0.500 |
| positive | 10332 | 0.500 |

Majority-class rate per-subject: min 0.500, median 0.500, max 0.500

Labels: the clip's target valence, the same for everyone who watched it. FACED as repackaged by braindecode on Hugging Face: 24 of the 28 clips (the 4 neutral clips are not in this copy), 26 channels at 200 Hz, last 30 s of each clip, no artifact rejection
