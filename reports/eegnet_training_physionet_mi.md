# EEGNet training on physionet_mi

Cost of one pass over 4,918 trials, batch size 64:

| device | seconds per pass | trials per second | one prediction (ms) | gap, stock | gap, as trained | trained on |
|---|---|---|---|---|---|---|
| cpu | 21.39 | 230 | 1.7 | 0.0e+00 | 0.0e+00 | cpu |
| mps | 2.38 | 2,064 | 1.6 | 1.6e-02 | 6.0e-08 | mps |

Output gap: the largest difference from the CPU's outputs on the same batch with the same
weights. Round-off is about 1e-6. "Stock" is EEGNet as braindecode builds it; "as trained" is
after `eegeval.device.place`, which repairs or refuses a device that does not reproduce the CPU.

Learning curve: trained on 3,918 trials, scored after every pass on
1,000 trials from 22 people it never trained on.
Chance on those people is 0.500. Device: mps.

| pass | training loss | held-out accuracy |
|---|---|---|
| 1 | 0.701 | 0.498 |
| 10 | 0.636 | 0.616 |
| 20 | 0.578 | 0.673 |
| 30 | 0.528 | 0.689 |
| 40 | 0.483 | 0.722 |
| 50 | 0.453 | 0.720 |
| 60 | 0.445 | 0.722 |
| 70 | 0.423 | 0.744 |
| 80 | 0.420 | 0.737 |
| 90 | 0.405 | 0.732 |
| 100 | 0.398 | 0.745 |

Best held-out accuracy: 0.745 at pass 100. Training loss went from
0.701 to 0.398. The best pass is read off the
held-out people, so it is an upper bound on what early stopping could have
reached, not a result.
