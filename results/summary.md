# Official 30-second presence prediction

All values are percentages. Neural results average five independent seeds; they are not an ensemble.

| Method | Glass accuracy | Gunshot accuracy | Baby cry accuracy | Macro accuracy | Macro F1 | Macro AP | Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLAP + linear | 81.40 | 65.00 | 89.60 | 78.67 | 76.13 | 87.25 | 87.31 |
| Window mean + linear | 73.40 | 60.80 | 83.00 | 72.40 | 69.36 | 78.12 | 79.21 |
| Window max pooling | 91.68 | 80.76 | 98.40 | 90.28 +/- 0.38 | 89.30 | 96.32 | 95.80 |
| Window attention pooling | 91.48 | 80.80 | 98.36 | 90.21 +/- 0.33 | 89.02 | 96.40 | 95.77 |
| LoRA + attention | 92.04 | 83.24 | 98.56 | 91.28 +/- 0.27 | 90.43 | 97.41 | 96.95 |

## Low false-positive operating points

VAL1 and VAL5 thresholds are selected on validation data at at most 1% and 5% FPR. The CSV reports both TEST recall and the actual TEST FPR; the validation constraint is not guaranteed on TEST.

| Method | VAL1 TEST recall / FPR | VAL5 TEST recall / FPR |
|---|---:|---:|
| CLAP + linear | 37.73 / 3.20 | 59.73 / 8.13 |
| Window mean + linear | 13.07 / 2.00 | 40.00 / 8.40 |
| Window max pooling | 73.97 / 1.39 | 85.60 / 6.45 |
| Window attention pooling | 74.59 / 1.63 | 85.84 / 6.51 |
| LoRA + attention | 77.65 / 1.07 | 87.15 / 5.57 |
