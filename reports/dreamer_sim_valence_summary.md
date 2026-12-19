| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation_naive_minus_loso | stimulus_leak_seen_minus_held_out |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.804 | 0.737 | 0.618 | 0.718 | 0.715 | 0.620 | 0.086 | 0.095 |
| riemann | 0.832 | 0.766 | 0.757 | 0.704 | 0.722 | 0.625 | 0.129 | 0.097 |
| chance (that split's test set) | 0.640 | 0.640 | 0.625 | 0.640 | 0.640 | 0.640 |  |  |

Chance (majority class): 0.640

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
| bandpower | 0.777 | 0.705 | 0.591 | 0.690 | 0.691 | 0.583 |
| riemann | 0.810 | 0.736 | 0.713 | 0.672 | 0.696 | 0.588 |

| class | trials | fraction |
|---|---|---|
| low_valence | 3975 | 0.640 |
| high_valence | 2235 | 0.360 |

Majority-class rate per-subject: min 0.500, median 0.667, max 0.833

Labels: simulated valence self-rating (1-5) > 3 is high, otherwise low. Ratings and signal are generated on DREAMER's design; none of it is DREAMER data
