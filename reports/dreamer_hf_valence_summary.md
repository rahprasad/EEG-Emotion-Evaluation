| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation_naive_minus_loso | stimulus_leak_seen_minus_held_out |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.640 | 0.568 | 0.552 | 0.600 | 0.588 | 0.586 | 0.040 | 0.001 |
| riemann | 0.668 | 0.582 | 0.570 | 0.575 | 0.570 | 0.556 | 0.093 | 0.014 |
| chance (that split's test set) | 0.606 | 0.606 | 0.583 | 0.606 | 0.606 | 0.606 |  |  |

Chance (majority class): 0.606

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
| bandpower | 0.591 | 0.520 | 0.507 | 0.553 | 0.547 | 0.545 |
| riemann | 0.629 | 0.539 | 0.530 | 0.533 | 0.534 | 0.519 |

| class | trials | fraction |
|---|---|---|
| low_valence | 3765 | 0.606 |
| high_valence | 2445 | 0.394 |

Majority-class rate per-subject: min 0.500, median 0.667, max 0.778

Labels: high or low valence as shipped in the Monash MONSTER copy of DREAMER on Hugging Face (1 is high). The 1 to 5 ratings are not in this copy, so the threshold is the copy's and was not re-derived: its card says 3 or higher is high, where this repo's DREAMER loader uses above 3. Clip identity is recovered from window order; presentation order is not recorded, so order is file order. Last 60 s of each clip, rebuilt from the copy's overlapping windows and cut without overlap
