| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation_naive_minus_loso | stimulus_leak_seen_minus_held_out |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.770 | 0.699 | 0.646 | 0.657 | 0.672 | 0.592 | 0.113 | 0.080 |
| riemann | 0.802 | 0.730 | 0.638 | 0.662 | 0.679 | 0.571 | 0.139 | 0.107 |
| chance (that split's test set) | 0.650 | 0.650 | 0.632 | 0.650 | 0.650 | 0.650 |  |  |

Chance (majority class): 0.650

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
| bandpower | 0.732 | 0.658 | 0.595 | 0.605 | 0.623 | 0.533 |
| riemann | 0.771 | 0.694 | 0.586 | 0.622 | 0.646 | 0.521 |

| class | trials | fraction |
|---|---|---|
| low_arousal | 4035 | 0.650 |
| high_arousal | 2175 | 0.350 |

Majority-class rate per-subject: min 0.500, median 0.611, max 0.944

Labels: simulated arousal self-rating (1-5) > 3 is high, otherwise low. Ratings and signal are generated on DREAMER's design; none of it is DREAMER data
