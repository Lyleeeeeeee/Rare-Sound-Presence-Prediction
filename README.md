# Rare Sound Presence Prediction

CMU 10-617 course project: efficient prediction of rare sound presence in official 30-second DCASE 2017 mixtures.

## Scope

Each recording is evaluated for a specified target: glass breaking, gunshot, or baby crying. These are three independent binary tasks. We predict whether the target is present; event timing is not an output of this study.

| Method | Description | Trainable parameters |
|---|---|---:|
| CLAP + linear | Average three consecutive 10-second CLAP embeddings, then logistic regression | 513 |
| Window mean + linear | Average local-window embeddings, then logistic regression | 513 |
| Window max pooling | Shared window classifier, maximum window logit | 65,793 |
| Window attention pooling | Shared window classifier with learned aggregation weights | 65,922 |
| LoRA + attention | Same attention head with rank-4 query/value adapters in the final audio attention block | 78,210 |

All window methods use 15 overlapping 4-second windows covering the complete recording. Each short window is right-zero-padded to the encoder's 10-second input. The original 30-second audio is retained.

## Setup

Use Python 3.12 and install the tested main-environment dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp configs/paths.example.json configs/paths.local.json
```

Set `archive_dir` to the downloaded official audio ZIPs and `clap_model_dir` to a complete local [laion/clap-htsat-unfused](https://huggingface.co/laion/clap-htsat-unfused) model directory. Relative paths are resolved from the repository root. Audio, pretrained weights, feature caches, and trained checkpoints remain outside Git.

The compact official recording manifest is included. List the 14 audio archives and verify downloaded files without extracting them:

```bash
.venv/bin/python run.py assets --list
.venv/bin/python run.py assets
.venv/bin/python run.py check
.venv/bin/python run.py test
```

`assets --list` prints source URLs. `assets` checks file sizes and MD5 values and writes verification markers. It does not download data. Unit tests do not require audio or model weights.

## Run the experiment

Train on official devtrain, select checkpoints and thresholds on devtest, and evaluate on the official evaluation split. Glass and gunshot have 500/500/500 recordings; the corrected baby-cry split has 491/496/500. Each class has 250 positive and 250 negative TEST examples. Existing clip labels supply all supervision.

Global options precede the command. Select `mps` for the original Mac setup, or `cpu` / `cuda` for another device. CUDA hardware has not been validated in this release.

```bash
.venv/bin/python run.py --run-dir runs/main --device mps pipeline lock

for task in glassbreak gunshot babycry; do
  .venv/bin/python run.py --run-dir runs/main --device mps pipeline cache-trainval "$task"
  .venv/bin/python run.py --run-dir runs/main --device mps pipeline fit "$task"
done

for task in glassbreak gunshot babycry; do
  .venv/bin/python run.py --run-dir runs/main --device mps pipeline cache-test "$task"
  .venv/bin/python run.py --run-dir runs/main --device mps pipeline evaluate "$task"
done

.venv/bin/python run.py --run-dir runs/main report
```

The protocol requires all configured neural fits to finish before TEST processing. Each neural method uses five paired seeds and 360 updates, with matched sample order and shared head initialization. The highest validation AP selects the checkpoint. Validation also selects classification and low-FPR thresholds. Linear probes fit TRAIN features only.

`configs/official30.json` records the fixed 30-second / 15-window protocol and optimization settings. Use a new run directory after changing code or configuration. Full feature extraction creates large caches; it is not needed to view or rebuild saved results.

## Report results

See [results/summary.md](results/summary.md) and [results/metrics.csv](results/metrics.csv). They contain only the five methods above. Included selected-method predictions allow rebuilding the table without audio or model weights:

```bash
.venv/bin/python run.py report --snapshot
```

Reports are written to the configured run directory under `reports/`. CSV values are fractions, while Markdown tables use percentages. Neural results are means of independent runs, not a prediction ensemble. Standard deviations describe optimizer-seed variation, not independent-source uncertainty.

We report accuracy, F1, AP, AUROC, and recall together with actual TEST FPR at validation-selected operating points. A low validation FPR does not guarantee the same TEST FPR. The snapshot is extracted from the existing official30 experiment; repository curation did not retrain models or change their reported scores.

The max/attention comparison uses the same local views and shared head structure. The global-linear versus window-classifier difference changes both views and head capacity, so its full gain cannot be attributed to pooling alone. Some source recordings were explored in earlier work, and foundation-model pretraining overlap has not been audited.

## Files

- `src/rare_sound/`: model, encoder adaptation, data checks, training, and reporting.
- `configs/`: experiment settings and an external-path example.
- `data/official30/`: recording manifest and audio-download checksums.
- `results/`: selected predictions and report tables.
- `tests/`: numerical, protocol, aggregation, and path-isolation checks.
- [`analysis/data_analysis/`](analysis/data_analysis/): reproducible TRAIN/VAL statistics, report figures, and a LaTeX snippet; no audio or model weights required. Its README gives the command and plotting dependency.

## References

- [DCASE 2017 Task 2: data and protocol](https://dcase.community/challenge2017/task-rare-sound-event-detection).
- Wu et al. [Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](https://arxiv.org/abs/2211.06687), 2022.
- Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), 2021.
