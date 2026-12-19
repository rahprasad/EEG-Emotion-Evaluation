| model | naive_trial | block_kfold | within_subject | loso | inflation_naive_minus_loso |
|---|---|---|---|---|---|
| bandpower | 0.598 | 0.598 | 0.568 | 0.588 | 0.010 |
| eegnet | 0.718 | 0.728 | 0.520 | 0.704 | 0.014 |
| riemann | 0.582 | 0.589 | 0.626 | 0.569 | 0.013 |
| chance (that split's test set) | 0.504 | 0.504 | 0.503 | 0.504 |  |

Chance (majority class): 0.504

| protocol | test blocks seen in train | test subjects seen in train |
|---|---|---|
| naive_trial | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 |
| within_subject | 0.00 | 1.00 |
| loso | 0.00 | 0.00 |

Balanced accuracy (mean per-class recall; 0.500 is no skill):

| model | naive_trial | block_kfold | within_subject | loso |
|---|---|---|---|---|
| bandpower | 0.598 | 0.598 | 0.568 | 0.588 |
| riemann | 0.582 | 0.589 | 0.626 | 0.568 |
| eegnet | 0.718 | 0.728 | 0.519 | 0.705 |

| class | trials | fraction |
|---|---|---|
| left_hand | 2480 | 0.504 |
| right_hand | 2438 | 0.496 |

Majority-class rate per-subject: min 0.500, median 0.511, max 0.533
