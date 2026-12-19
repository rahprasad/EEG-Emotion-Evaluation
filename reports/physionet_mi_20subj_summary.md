| model | naive_trial | block_kfold | within_subject | loso | inflation_naive_minus_loso |
|---|---|---|---|---|---|
| bandpower | 0.536 | 0.561 | 0.530 | 0.523 | 0.012 |
| eegnet | 0.540 | 0.556 | 0.533 | 0.583 | -0.043 |
| riemann | 0.539 | 0.582 | 0.610 | 0.540 | -0.001 |
| chance (that split's test set) | 0.506 | 0.506 | 0.507 | 0.506 |  |

Chance (majority class): 0.506

| protocol | test blocks seen in train | test subjects seen in train |
|---|---|---|
| naive_trial | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 |
| within_subject | 0.00 | 1.00 |
| loso | 0.00 | 0.00 |

Balanced accuracy (mean per-class recall; 0.500 is no skill):

| model | naive_trial | block_kfold | within_subject | loso |
|---|---|---|---|---|
| bandpower | 0.535 | 0.561 | 0.530 | 0.523 |
| riemann | 0.539 | 0.582 | 0.610 | 0.540 |
| eegnet | 0.539 | 0.555 | 0.532 | 0.583 |

| class | trials | fraction |
|---|---|---|
| left_hand | 455 | 0.506 |
| right_hand | 445 | 0.494 |

Majority-class rate per-subject: min 0.511, median 0.511, max 0.533
