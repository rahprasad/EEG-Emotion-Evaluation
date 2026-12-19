| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation_naive_minus_loso | stimulus_leak_seen_minus_held_out |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.633 | 0.564 | 0.614 | 0.510 | 0.511 | 0.483 | 0.123 | 0.027 |
| riemann | 0.651 | 0.561 | 0.608 | 0.494 | 0.488 | 0.503 | 0.157 | -0.015 |
| chance (that split's test set) | 0.563 | 0.563 | 0.544 | 0.563 | 0.563 | 0.563 |  |  |

Chance (majority class): 0.563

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
| bandpower | 0.613 | 0.545 | 0.603 | 0.496 | 0.499 | 0.472 |
| riemann | 0.639 | 0.548 | 0.590 | 0.487 | 0.482 | 0.498 |

| class | trials | fraction |
|---|---|---|
| low_arousal | 3495 | 0.563 |
| high_arousal | 2715 | 0.437 |

Majority-class rate per-subject: min 0.500, median 0.611, max 0.778

Labels: high or low arousal as shipped in the Monash MONSTER copy of DREAMER on Hugging Face (1 is high). The 1 to 5 ratings are not in this copy, so the threshold is the copy's and was not re-derived: its card says 3 or higher is high, where this repo's DREAMER loader uses above 3. Clip identity is recovered from window order; presentation order is not recorded, so order is file order. Last 60 s of each clip, rebuilt from the copy's overlapping windows and cut without overlap
