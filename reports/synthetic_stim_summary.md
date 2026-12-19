| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation_naive_minus_loso | stimulus_leak_seen_minus_held_out |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.838 | 0.752 | 0.726 | 0.642 | 0.685 | 0.452 | 0.196 | 0.233 |
| riemann | 0.529 | 0.438 | 0.575 | 0.444 | 0.454 | 0.388 | 0.085 | 0.065 |
| chance (that split's test set) | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 |  |  |

Chance (majority class): 0.333

| protocol | test blocks seen in train | test subjects seen in train | test stimuli seen in train |
|---|---|---|---|
| naive_trial | 1.00 | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 | 1.00 |
| within_subject | 0.00 | 1.00 | 0.00 |
| loso | 0.00 | 0.00 | 1.00 |
| loso_stimulus_seen | 0.00 | 0.00 | 1.00 |
| loso_stimulus | 0.00 | 0.00 | 0.00 |

Balanced accuracy (mean per-class recall; 0.333 is no skill):

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus |
|---|---|---|---|---|---|---|
| bandpower | 0.838 | 0.752 | 0.726 | 0.642 | 0.685 | 0.452 |
| riemann | 0.529 | 0.438 | 0.575 | 0.444 | 0.454 | 0.388 |

| class | trials | fraction |
|---|---|---|
| class_0 | 576 | 0.333 |
| class_1 | 576 | 0.333 |
| class_2 | 576 | 0.333 |

Majority-class rate per-subject: min 0.333, median 0.333, max 0.333

Labels: one class per stimulus, assigned by construction
