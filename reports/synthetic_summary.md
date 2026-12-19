| model | naive_trial | block_kfold | within_subject | loso | inflation_naive_minus_loso |
|---|---|---|---|---|---|
| bandpower | 0.792 | 0.643 | 0.790 | 0.560 | 0.232 |
| riemann | 0.577 | 0.464 | 0.705 | 0.424 | 0.152 |
| chance (that split's test set) | 0.417 | 0.417 | 0.464 | 0.417 |  |

Chance (majority class): 0.417

| protocol | test blocks seen in train | test subjects seen in train |
|---|---|---|
| naive_trial | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 |
| within_subject | 0.00 | 1.00 |
| loso | 0.00 | 0.00 |

Balanced accuracy (mean per-class recall; 0.333 is no skill):

| model | naive_trial | block_kfold | within_subject | loso |
|---|---|---|---|---|
| bandpower | 0.778 | 0.612 | 0.774 | 0.543 |
| riemann | 0.561 | 0.423 | 0.671 | 0.412 |

| class | trials | fraction |
|---|---|---|
| class_0 | 320 | 0.417 |
| class_1 | 168 | 0.219 |
| class_2 | 280 | 0.365 |

Majority-class rate per-subject: min 0.375, median 0.500, max 0.750
