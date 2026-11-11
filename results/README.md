# Results

This is the current recording-presence snapshot for the official 30-second DCASE 2017 Task 2 mixtures. The main comparison has **nine models**, three tasks and seeds 0/1/2 (81 fits). It combines preserved MLP/CNN/CLAP predictions with the verified Phan-DNN experiment and the new fixed-protocol Lim rerun.

## Read first

- [summary.md](summary.md): all nine main models and low-FPR operating points.
- [baselines.md](baselines.md): MLP, CNN, Lim and Phan-DNN, used in the midway report.
- [metrics.csv](metrics.csv): per-task and macro metrics with seed SD.
- [provenance/](provenance/): source revisions, protocols and verification records.
- [historical/](historical/): explicitly labeled earlier aggregates whose raw outputs are unavailable.

## Recreate the tables

From the repository root:

```bash
python run.py report --snapshot
```

The command reads `predictions/` and writes a fresh table under `runs/official30/reports/`; it needs no audio, pretrained weights or retraining. The main configuration and saved snapshot contain the same nine model IDs. Incomplete or unexpected model/seed coverage is rejected.

## Figures

```bash
python -m pip install -r analysis/results/requirements.txt
python analysis/results/plot_results.py
python analysis/results/export_latex.py
```

Both figures include **MLP, CNN, Lim and Phan-DNN**:

![Four-model training curves](figures/training_curves.png)

![Four-model TEST performance](figures/test_metrics.png)

The training CSV and fit logs contain all nine class/seed runs per baseline, with 15 checkpoints each. Training BCE is the logged minibatch loss; ribbons are sample SD over class/seed runs, not confidence intervals. TEST error bars are SD over three seeds. Macro SD averages classes within each seed before computing the sample SD.

## Saved records

| Location | Contents |
|---|---|
| `predictions/<task>.json` | Recording IDs, labels, TEST probabilities, VAL thresholds and metrics for all nine models |
| `validation/<task>.json` | Selected-checkpoint VAL probabilities, thresholds and selection updates |
| `fit_logs/<baseline>/` | Complete saved fit records for the four baselines |
| `training_curves.csv` | Mean/SD derived from the 36 baseline fit logs |
| `provenance/verification.json` | Recomputed ranking/decision metrics and VAL threshold checks |
| `provenance/sources.json` | Pinned source revisions, fit hashes and the Lim rerun audit |

Audio, feature caches and trained checkpoints remain outside Git. The log-mel frontend uses the complete recording and TRAIN-only band normalization. No timing labels or external interference enter training. TEST recording IDs and labels match across all methods.

Phan-DNN retains the paper's DNN hidden widths and background-rejection dropout, with the shared log-mel frontend, max frame score and clip BCE. The optional historical Temporal CNN + attention is a separate custom method. Its older score does not identify the DNN or the separate paper-inspired CNN.

## Interpretation

All values average independent seeds, not an ensemble. VAL selects checkpoints and thresholds; low-FPR tables report actual TEST FPR because validation constraints need not transfer. Fixed updates do not guarantee convergence, and model capacity, frontend and pretraining differ. Three-seed SD measures optimization variability, not independent-source uncertainty. TEST was examined in earlier project work; this is an exploratory course-project comparison.

The historical seven-model provenance is retained for its original snapshot. Its file hashes refer to that pinned revision, not the newly combined JSON files. New log-mel protocol fingerprints may include the shared local CLAP asset hash; those baselines do not load CLAP weights. Timing measurements distinguish training/validation from cached-feature inference and omit an end-to-end comparison where it was not measured.
