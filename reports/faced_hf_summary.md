| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus | inflation_naive_minus_loso | stimulus_leak_seen_minus_held_out |
|---|---|---|---|---|---|---|---|---|
| bandpower | 0.232 | 0.180 | 0.194 | 0.209 | 0.221 | 0.166 | 0.023 | 0.055 |
| riemann | 0.229 | 0.139 | 0.189 | 0.189 | 0.194 | 0.145 | 0.040 | 0.049 |
| chance (that split's test set) | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 |  |  |

Chance (majority class): 0.125

| protocol | test blocks seen in train | test subjects seen in train | test stimuli seen in train |
|---|---|---|---|
| naive_trial | 1.00 | 1.00 | 1.00 |
| block_kfold | 0.00 | 1.00 | 1.00 |
| within_subject | 0.00 | 1.00 | 0.00 |
| loso | 0.00 | 0.00 | 1.00 |
| loso_stimulus_seen | 0.00 | 0.00 | 1.00 |
| loso_stimulus | 0.00 | 0.00 | 0.00 |

Balanced accuracy (mean per-class recall; 0.125 is no skill):

| model | naive_trial | block_kfold | within_subject | loso | loso_stimulus_seen | loso_stimulus |
|---|---|---|---|---|---|---|
| bandpower | 0.232 | 0.180 | 0.194 | 0.209 | 0.221 | 0.166 |
| riemann | 0.229 | 0.139 | 0.189 | 0.189 | 0.194 | 0.145 |

| class | trials | fraction |
|---|---|---|
| anger | 2583 | 0.125 |
| disgust | 2583 | 0.125 |
| fear | 2583 | 0.125 |
| sadness | 2583 | 0.125 |
| amusement | 2583 | 0.125 |
| inspiration | 2583 | 0.125 |
| joy | 2583 | 0.125 |
| tenderness | 2583 | 0.125 |

Majority-class rate per-subject: min 0.125, median 0.125, max 0.125

Labels: the clip's target emotion, the same for everyone who watched it. FACED as repackaged by braindecode on Hugging Face: 24 of the 28 clips (the 4 neutral clips are not in this copy), 26 channels at 200 Hz, last 30 s of each clip, no artifact rejection
