# Official 30-second presence prediction

All values are percentages. Results average three independent seeds (0/1/2); they are not an ensemble.

| Method | Glass accuracy | Gunshot accuracy | Baby cry accuracy | Macro accuracy | Macro F1 | Macro AP | Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: CLAP + linear + max, 3 x 10s | 88.20 | 74.73 | 97.20 | 86.71 +/- 0.17 | 86.06 | 93.55 | 92.47 |
| D: CLAP global windows + MLP + self-attention + max | 94.13 | 82.87 | 97.93 | 91.64 +/- 0.38 | 90.89 | 97.21 | 96.68 |
| F: LoRA-CLAP global windows + MLP + self-attention + max | 93.53 | 81.80 | 98.20 | 91.18 +/- 0.66 | 90.29 | 97.18 | 96.72 |
| Previous E: encoder LoRA + temporal MLP + max | 91.13 | 86.67 | 98.60 | 92.13 +/- 0.53 | 91.80 | 97.79 | 97.31 |

## Low false-positive operating points

VAL1 and VAL5 thresholds are selected on validation data at at most 1% and 5% FPR. The CSV reports both TEST recall and the actual TEST FPR; the validation constraint is not guaranteed on TEST.

| Method | VAL1 TEST recall / FPR | VAL5 TEST recall / FPR |
|---|---:|---:|
| A: CLAP + linear + max, 3 x 10s | 65.20 / 2.22 | 77.56 / 5.82 |
| D: CLAP global windows + MLP + self-attention + max | 79.29 / 1.64 | 87.69 / 4.84 |
| F: LoRA-CLAP global windows + MLP + self-attention + max | 80.49 / 2.13 | 87.20 / 4.71 |
| Previous E: encoder LoRA + temporal MLP + max | 77.16 / 1.29 | 88.00 / 5.20 |
