# Rare Sound Presence Prediction with Temporal CLAP

**Weakly supervised recording-level audio classification · DCASE 2017 · Parameter-efficient adaptation**

Carnegie Mellon University — Intermediate Deep Learning (10-617), Fall 2026. Collaborative course research project.

> **92.60 ± 0.80% macro test accuracy · 97.92% macro AP**
>  
> The main projection-LoRA model, averaged over three independent training seeds. These are clip-level presence metrics, not event-localization leaderboard scores.

## Overview

Rare acoustic events can be short relative to the surrounding audio. This project asks whether a model can predict **whether an event occurs in a recording** without supervision indicating exactly when it occurs.

We use the official, unchanged 30-second DCASE 2017 Task 2 mixtures. Glass breaking, gunshot, and baby crying are modeled as three independent binary presence tasks. The comparison includes four log-mel baselines and three CLAP-based models using matched temporal inputs.

**Recording → overlapping views → CLAP temporal map → shared position-wise classifier → max-pooled logits → sigmoid presence score**

## Results

All values below are percentages from [the main results table](results/summary.md). Macro accuracy reports mean ± sample standard deviation over independent seeds 0/1/2, not an ensemble.

| Method | Macro accuracy ↑ | Macro F1 ↑ | Macro AP ↑ | Macro AUROC ↑ |
|---|---:|---:|---:|---:|
| 2017-style MLP (presence adaptation) | 86.51 ± 0.78 | 85.42 | 94.63 | 93.61 |
| 2017-style CNN (presence adaptation) | 86.82 ± 4.28 | 86.88 | 92.47 | 92.66 |
| Lim-inspired 1D-CRNN (presence adaptation) | 88.80 ± 1.45 | 88.07 | 95.97 | 95.54 |
| Phan-DNN (presence adaptation) | 85.09 ± 0.23 | 83.37 | 94.34 | 93.36 |
| B — CLAP temporal + linear + max | 87.60 ± 0.24 | 87.08 | 95.47 | 94.79 |
| C — CLAP temporal + MLP + max | 92.09 ± 0.32 | 91.74 | 97.78 | 97.31 |
| E — CLAP projection LoRA + MLP + max | **92.60 ± 0.80** | **92.29** | **97.92** | **97.47** |

The [full table](results/summary.md) includes per-class accuracy and validation-selected low-false-positive operating points. [Additional results](results/additional/README.md) preserve A (three global chunks), D (global-window self-attention), F (global-window self-attention with LoRA), and the archived encoder-LoRA E without rewriting their measured scores.

## Approach

### Temporal representations and weak supervision

All three main CLAP models use the same 15 overlapping four-second views of each recording. The final temporal map supplies 13 valid positions per view (195 total). A shared classifier scores each position, then max-pools logits before sigmoid. Padding anchors are excluded; temporal positions have contextual receptive fields rather than being independent short crops. Neither onset nor offset labels are used for training.

| Model | Representation / adaptation | Readout | Trainable parameters |
|---|---|---|---:|
| **B** | Frozen CLAP temporal features | Shared linear + max | 513 |
| **C** | Frozen CLAP temporal features | Shared MLP + max | 65,793 |
| **E** | Frozen encoder; projection LoRA | Shared MLP + max | 75,009 |

B vs. C changes the head on identical frozen features. C vs. E tests projection adaptation with the same temporal readout. Main E adapts both pretrained projection linear layers (rank 4, alpha 4; 9,216 adapter parameters). The previous global-readout versions are preserved in Git history.

### Data and evaluation

| Task | TRAIN / devtrain | VAL / devtest | TEST / evaltest |
|---|---:|---:|---:|
| Glass breaking | 500 | 500 | 500 |
| Gunshot | 500 | 500 | 500 |
| Baby crying | 491 | 496 | 500 |

The corrected baby-cry counts are retained; TEST is balanced per task. No mixtures are regenerated, no interference is added, and splits remain official. The training protocol uses three paired seeds (0/1/2), 360 AdamW updates, and effective batch size 32; head LR 0.001, adapter LR 0.0001, and weight decay 0.0001. CLAP microbatch size is four recordings.

The earliest checkpoint at the highest validation AP is selected. Accuracy and low-FPR thresholds are selected on validation data only. Actual TEST recall and FPR are reported together, since a validation FPR constraint need not hold on TEST. See [data provenance](data/README.md) and [result provenance](results/README.md).

## Reproduce the study

### 1. Environment and assets

Use Python 3.12 and pinned dependencies.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp configs/paths.example.json configs/paths.local.json
python run.py models
python run.py models --all
```

Configure `archive_dir` with the official downloaded mixture ZIPs and `clap_model_dir` with the complete local [laion/clap-htsat-unfused checkpoint](https://huggingface.co/laion/clap-htsat-unfused). Relative paths resolve from the repository root.

```bash
python run.py assets --list
# Download the listed official archives into archive_dir.
python run.py assets
python run.py check
python run.py test
```

The assets command verifies files and checksums; it does not download recordings. The tests need neither raw audio nor pretrained weights; the baseline-only configuration does not require CLAP assets.

### 2. Recreate result tables without retraining

```bash
python run.py report --snapshot
python run.py report --snapshot --additional
```

These commands read included predictions and reproduce the seven-model main table and separate additional table in their respective report folders. No audio, weights, or retraining are necessary. See [results instructions](results/README.md) for unchanged four-baseline figures and tables.

### 3. Train the seven main models

<details>
<summary>Full training, freeze and evaluation commands</summary>

Use a fresh output directory when changing source code or configuration. Source/configuration/data fingerprints reject incompatible prior runs.

```bash
for task in glassbreak gunshot babycry; do
  python run.py --run-dir runs/main_temporal --device mps cache --task "$task" --features logmel --split trainval
  python run.py --run-dir runs/main_temporal --device mps cache --task "$task" --features clap15_temporal --split trainval --latents
done
python run.py --run-dir runs/main_temporal --device mps train
python run.py --run-dir runs/main_temporal --device mps freeze
for task in glassbreak gunshot babycry; do
  python run.py --run-dir runs/main_temporal --device mps cache --task "$task" --features logmel --split test
  python run.py --run-dir runs/main_temporal --device mps cache --task "$task" --features clap15_temporal --split test --latents
done
python run.py --run-dir runs/main_temporal --device mps evaluate
python run.py --run-dir runs/main_temporal report
```

All configured fits must finish before TEST extraction/evaluation. For one fit, add e.g. `train --task glassbreak --model clap_15x4_linear_max --seed 0`. Baseline-only runs may specify `configs/baselines.json` via `RARE_SOUND_EXPERIMENT_CONFIG` and prepare log-mel features only. Additional-model runs use `configs/additional.json`, their separate global `clap3`/`clap15` caches, and their own run directory.

The projected temporal B/C cache contains 195 × 512 vectors. Adding `--latents` also stores 195 × 768 frozen pre-projection vectors for E during the same encoder pass. Main projection E needs no encoder prefix; additional encoder-LoRA models retain the original prefix workflow. Cache kinds remain distinct.

</details>

## Repository organization

| Location | Contents |
|---|---|
| [`src/rare_sound/models/`](src/rare_sound/models/README.md) | Architectures, model registry, optional variants |
| [`src/rare_sound/data/`](src/rare_sound/data/) | Audio loading, asset verification, feature caching |
| [`src/rare_sound/training/`](src/rare_sound/training/) | Presence BCE, training, checkpoints, freeze gate |
| [`src/rare_sound/evaluation/`](src/rare_sound/evaluation/) | Inference, metrics, thresholds, result generation |
| [`data/`](data/README.md) | Official dataset registry, recording IDs, and labels |
| [`analysis/data_analysis/`](analysis/data_analysis/README.md) | TRAIN/VAL descriptive analysis |
| [`analysis/results/`](analysis/results/) | Four-baseline plots and LaTeX tables |
| [`results/`](results/README.md) | Main snapshot, predictions, provenance |
| [`results/additional/`](results/additional/README.md) | Additional models and archived experiments |
| [`tests/`](tests/) | Data, model, training, scope, and evaluation checks |

No audio waveforms, model weights, feature caches, or trained checkpoints are tracked in the current Git tree.

## Limitations and integrity

- Main E is the audited projection-LoRA model (92.60 ± 0.80% macro accuracy). The previous encoder-LoRA E (92.13 ± 0.53%) remains in additional results. Paired accuracy changes are +1.67, +0.67, and −0.93 pp; this change is **not a consistent improvement across all seeds**.
- Three-seed standard deviation measures optimization variability, not independent recording-source uncertainty. TEST has been examined in earlier project work; CLAP pretraining overlap has not been audited.
- Recorded cache-fit timings exclude initial backbone extraction and are not end-to-end inference benchmarks. Native models and encoder/projection adaptation use Apple MPS, and small frozen CLAP heads use CPU.
- The study predicts presence, not temporal boundaries, so the results should not be compared directly to event-localization leaderboard metrics.

## References

- [DCASE 2017 Task 2](https://dcase.community/challenge2017/task-rare-sound-event-detection) · [Official baseline](https://github.com/TUT-ARG/DCASE2017-baseline-system)
- [Lim et al. report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Lim_204.pdf) · [Phan et al. report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf)
- [CLAP](https://arxiv.org/abs/2211.06687) · [LoRA](https://arxiv.org/abs/2106.09685)

## Availability and attribution

This repository documents a collaborative Fall 2026 research project by Feng Lin and Yixin Huang. It includes the implementation, experiment configuration, evaluation summaries, and reproducibility metadata. No raw audio, pretrained model weights, or trained checkpoints are bundled. Obtain the recordings from their original [development](https://zenodo.org/records/401395) and [evaluation](https://zenodo.org/records/1160455) sources and follow the relevant dataset and model licenses. The presence of source code in this repository does not grant additional rights to third-party materials.
