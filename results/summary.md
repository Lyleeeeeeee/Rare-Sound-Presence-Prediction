# Official 30-second presence prediction

All values are percentages. Results average three independent seeds (0/1/2); they are not an ensemble.

| Method | Glass accuracy | Gunshot accuracy | Baby cry accuracy | Macro accuracy | Macro F1 | Macro AP | Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2017-style MLP (presence adaptation) | 92.80 | 83.60 | 83.13 | 86.51 +/- 0.78 | 85.42 | 94.63 | 93.61 |
| 2017-style CNN (presence adaptation) | 93.80 | 73.80 | 92.87 | 86.82 +/- 4.28 | 86.88 | 92.47 | 92.66 |
| Lim 1D-CRNN (clip-presence adaptation) | 90.47 | 85.73 | 92.53 | 89.58 +/- 1.08 | 89.30 | 96.51 | 96.04 |
| Phan AED-Net (previous adaptation; rerun pending) | 92.53 | 88.67 | 93.07 | 91.42 +/- 0.42 | 91.27 | 97.28 | 96.76 |
| CLAP + linear + max, 3 x 10s | 88.20 | 74.73 | 97.20 | 86.71 +/- 0.17 | 86.06 | 93.55 | 92.47 |
| CLAP + linear + max, 15 x 4s | 89.60 | 78.73 | 97.60 | 88.64 +/- 0.08 | 87.77 | 95.16 | 94.49 |
| CLAP + MLP + max, 15 x 4s | 91.20 | 80.53 | 98.53 | 90.09 +/- 0.14 | 89.09 | 96.32 | 95.78 |
| CLAP + MLP + self-attention + max | 94.13 | 82.87 | 97.93 | 91.64 +/- 0.38 | 90.89 | 97.21 | 96.68 |
| LoRA-CLAP + MLP + max | 92.73 | 83.00 | 98.60 | 91.44 +/- 0.14 | 90.53 | 97.33 | 96.89 |

The Lim row is a clip-presence adaptation of Lim et al.'s 1D-CRNN. The earlier
Phan row was produced by an attention-based placeholder and is retained only for
provenance; the current paper-aligned CNN implementation must be rerun before
its metrics are used for comparison. Both adaptations use the shared 40-band
log-mel frontend, clip labels, and clip BCE rather than the original
frame-supervised challenge objectives.

## Low false-positive operating points

VAL1 and VAL5 thresholds are selected on validation data at at most 1% and 5% FPR. The CSV reports both TEST recall and the actual TEST FPR; the validation constraint is not guaranteed on TEST.

| Method | VAL1 TEST recall / FPR | VAL5 TEST recall / FPR |
|---|---:|---:|
| 2017-style MLP (presence adaptation) | 67.02 / 2.58 | 78.40 / 7.20 |
| 2017-style CNN (presence adaptation) | 67.33 / 2.31 | 78.40 / 7.29 |
| Lim 1D-CRNN (clip-presence adaptation) | 78.27 / 3.20 | 86.89 / 7.69 |
| Phan AED-Net (previous adaptation; rerun pending) | 75.29 / 1.51 | 88.49 / 6.49 |
| CLAP + linear + max, 3 x 10s | 65.20 / 2.22 | 77.56 / 5.82 |
| CLAP + linear + max, 15 x 4s | 66.36 / 1.38 | 79.64 / 5.11 |
| CLAP + MLP + max, 15 x 4s | 74.31 / 1.51 | 85.24 / 6.27 |
| CLAP + MLP + self-attention + max | 79.29 / 1.64 | 87.69 / 4.84 |
| LoRA-CLAP + MLP + max | 77.73 / 1.20 | 87.24 / 5.82 |
