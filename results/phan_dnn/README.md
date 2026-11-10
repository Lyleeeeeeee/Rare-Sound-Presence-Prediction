# Phan-DNN: presence-only baseline

Official DCASE 2017 Task 2 mixtures and splits; three independent binary presence tasks. All values below are percentages, averaging seeds 0/1/2. SD is across independent fits, not an ensemble or a confidence interval.

## Comparison under the shared training budget

| Model | Parameters | Glass accuracy | Gunshot accuracy | Baby cry accuracy | Macro accuracy +/- SD | Macro F1 | Macro AP | Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2017-style MLP | 12,651 | 92.80 | 83.60 | 83.13 | 86.51 +/- 0.78 | 85.42 | 94.63 | 93.61 |
| 2017-style CNN | 482,785 | 93.80 | 73.80 | 92.87 | 86.82 +/- 4.28 | 86.88 | 92.47 | 92.66 |
| Phan-DNN | 366,337 | 92.80 | 80.87 | 81.60 | 85.09 +/- 0.23 | 83.37 | 94.34 | 93.36 |

These are retrained presence adaptations, not original leaderboard scores. MLP/CNN values come from the existing pinned prediction snapshot; their TEST filenames and labels match the new run exactly. The CNN has substantial gunshot seed variability under the fixed budget; this table does not establish the best achievable performance of any architecture.

## Low false-positive operating points

Thresholds target at most 1% or 5% FPR on VAL. Both recall and actual FPR below are measured on TEST and macro-averaged across classes/seeds; TEST FPR is not constrained to the VAL budget.

| Model | VAL1 TEST recall / FPR | VAL5 TEST recall / FPR |
|---|---:|---:|
| 2017-style MLP | 67.02 / 2.58 | 78.40 / 7.20 |
| 2017-style CNN | 67.33 / 2.31 | 78.40 / 7.29 |
| Phan-DNN | 65.60 / 1.91 | 75.78 / 5.11 |

## What is retained from Phan

The [Phan 2017 technical report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf), Table 1, supplies hidden widths 512/256/512. We use ReLU and the binary background-rejection branch's dropout 0.5. The shared frontend supplies five 40-bin log-mel frames per input. Maximum frame logit produces a clip logit; training uses only clip BCE.

The paper's log-Gammatone frontend, frame labels, boundary regression and two-stage pipeline are not reproduced. This DNN is separate from the earlier Phan-labeled CNN/attention implementation. No earlier Phan score is reused.

## Protocol and measured cost

360 AdamW updates per fit, effective batch 32, microbatch 4, learning rate 0.001, weight decay 0.0001. TRAIN-only normalization; VAL AP checkpoint selection every 24 updates; VAL-only decision thresholds. All nine fits were frozen before this new TEST evaluation. TEST was examined in prior project work, so the comparison is exploratory.

All nine TRAIN/VAL fits took 360.8 seconds in total on Apple MPS (PyTorch 2.14.1). Cached-feature inference averaged 0.73 ms per recording. Inference excludes decoding/frontend, normalization/cache loading and model loading. Existing feature caches were reused; no end-to-end inference claim is made. Memory fields are sampled allocations, not peaks.

See `runtime.json`, `verification.json`, `provenance.json` and `PROTOCOL.md`. Per-recording TEST probabilities and TRAIN/VAL fit records are included; checkpoints and audio remain outside Git. The original run source is based on commit e5390256bf52800649b1d769c980319b45a54d4b. The publication also preserves a subsequent main-branch Phan-CNN edit; the new DNN, trainer, frontend and configuration are identical to the run source.

## Recreate the table without audio or training

From the repository root:

```bash
RARE_SOUND_EXPERIMENT_CONFIG="$PWD/configs/phan_dnn.json" python run.py --run-dir results/phan_dnn report --out runs/phan_dnn_snapshot
```

`metrics.csv` and `summary.md` describe the new DNN. `comparison.csv` additionally includes the seven previously saved methods, without treating their earlier results as new fits. For a new training run, follow the optional-baseline commands in the main README and use a fresh run directory.
