# Official 30-second presence prediction

All values are percentages. Results average three independent seeds (0/1/2); they are not an ensemble.

| Method | Glass accuracy | Gunshot accuracy | Baby cry accuracy | Macro accuracy | Macro F1 | Macro AP | Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phan-DNN (presence adaptation) | 92.80 | 80.87 | 81.60 | 85.09 +/- 0.23 | 83.37 | 94.34 | 93.36 |

## Low false-positive operating points

VAL1 and VAL5 thresholds are selected on validation data at at most 1% and 5% FPR. The CSV reports both TEST recall and the actual TEST FPR; the validation constraint is not guaranteed on TEST.

| Method | VAL1 TEST recall / FPR | VAL5 TEST recall / FPR |
|---|---:|---:|
| Phan-DNN (presence adaptation) | 65.60 / 1.91 | 75.78 / 5.11 |
