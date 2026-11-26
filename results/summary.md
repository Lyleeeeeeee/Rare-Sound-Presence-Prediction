# Official 30-second presence prediction

All values are percentages. Results average three independent seeds (0/1/2); they are not an ensemble.

| Method | Glass accuracy | Gunshot accuracy | Baby cry accuracy | Macro accuracy | Macro F1 | Macro AP | Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2017-style MLP (presence adaptation) | 92.80 | 83.60 | 83.13 | 86.51 +/- 0.78 | 85.42 | 94.63 | 93.61 |
| 2017-style CNN (presence adaptation) | 93.80 | 73.80 | 92.87 | 86.82 +/- 4.28 | 86.88 | 92.47 | 92.66 |
| Lim 1D-CRNN (presence adaptation) | 92.33 | 88.27 | 85.80 | 88.80 +/- 1.45 | 88.07 | 95.97 | 95.54 |
| Phan-DNN (presence adaptation) | 92.80 | 80.87 | 81.60 | 85.09 +/- 0.23 | 83.37 | 94.34 | 93.36 |
| B: CLAP temporal + linear + max, 195 positions | 86.47 | 80.67 | 95.67 | 87.60 +/- 0.24 | 87.08 | 95.47 | 94.79 |
| CLAP temporal + MLP + max, 195 positions | 91.33 | 86.13 | 98.80 | 92.09 +/- 0.32 | 91.74 | 97.78 | 97.31 |
| E: CLAP projection LoRA + MLP + max, 195 positions | 91.67 | 87.33 | 98.80 | 92.60 +/- 0.80 | 92.29 | 97.92 | 97.47 |

## Low false-positive operating points

VAL1 and VAL5 thresholds are selected on validation data at at most 1% and 5% FPR. The CSV reports both TEST recall and the actual TEST FPR; the validation constraint is not guaranteed on TEST.

| Method | VAL1 TEST recall / FPR | VAL5 TEST recall / FPR |
|---|---:|---:|
| 2017-style MLP (presence adaptation) | 67.02 / 2.58 | 78.40 / 7.20 |
| 2017-style CNN (presence adaptation) | 67.33 / 2.31 | 78.40 / 7.29 |
| Lim 1D-CRNN (presence adaptation) | 75.96 / 3.73 | 84.31 / 6.89 |
| Phan-DNN (presence adaptation) | 65.60 / 1.91 | 75.78 / 5.11 |
| B: CLAP temporal + linear + max, 195 positions | 67.51 / 1.20 | 78.71 / 6.18 |
| CLAP temporal + MLP + max, 195 positions | 78.44 / 0.93 | 87.33 / 4.93 |
| E: CLAP projection LoRA + MLP + max, 195 positions | 77.78 / 0.62 | 88.36 / 3.42 |
