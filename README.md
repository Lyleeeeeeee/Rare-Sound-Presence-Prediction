# Rare Sound Presence Prediction

CMU 10-617 course project on the official DCASE 2017 Task 2 mixtures. Each input is an unchanged 30-second recording. Glass breaking, gunshot and baby crying are three independent binary presence tasks; training does not use event onset/offset labels.

## Main results

The main comparison contains **seven models**: four log-mel baselines (2017-style MLP/CNN, Lim-inspired CRNN and Phan-DNN) plus three CLAP models using identical temporal features:

| Model | Definition | Trainable parameters |
|---|---|---:|
| B | Frozen CLAP temporal features + linear + max | 513 |
| C | Frozen CLAP temporal features + MLP + max | 65,793 |
| E | Frozen encoder; projection LoRA + temporal MLP/max | 75,009 |

All three use 15 overlapping four-second views. CLAP's final temporal map supplies 13 valid positions per view; a shared classifier scores all 195 positions and max combines logits before sigmoid. Padding anchors are excluded. This adds no timing supervision. Positions have contextual receptive fields and are not independent short crops.

[Main table](results/summary.md) contains the four baselines and B/C/E only. [Additional results](results/additional/README.md) preserve A (three global chunks), D (global-window self-attention), F (global-window self-attention plus LoRA), and the previous encoder-LoRA E. Their existing scores are retained without new training. Main E is now the audited projection-LoRA version (92.60 +/- 0.80% accuracy); the previous E remains at 92.13 +/- 0.53% in the additional table. Paired seed gains are +1.67, +0.67 and -0.93 percentage points, so this promotion does not establish a consistent win across seeds. The previous global-readout B/C/E remain in Git history.

## Repository map

| Location | Purpose |
|---|---|
| [src/rare_sound/models/](src/rare_sound/models/README.md) | Architectures, main catalog and optional models |
| [src/rare_sound/data/](src/rare_sound/data/) | Audio loading, asset verification and feature caches |
| [src/rare_sound/training/](src/rare_sound/training/) | Presence BCE, checkpoints and TRAIN/VAL freeze gate |
| [src/rare_sound/evaluation/](src/rare_sound/evaluation/) | Inference, metrics, thresholds and report generation |
| [data/](data/README.md) | Official recording IDs, labels and download registry |
| [analysis/data_analysis/](analysis/data_analysis/README.md) | TRAIN/VAL descriptive analysis |
| [analysis/results/](analysis/results/) | Four-baseline result figures and LaTeX tables |
| [results/](results/README.md) | Seven-model main snapshot and provenance |
| [results/additional/](results/additional/) | Preserved A/D/F snapshot and provenance |
| [tests/](tests/) | Data, model, training, scope and evaluation checks |

Audio, weights, feature caches and trained checkpoints stay outside Git. The code and documentation are in English.

## Setup

Use Python 3.12 and the pinned dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp configs/paths.example.json configs/paths.local.json
python run.py models
python run.py models --all
```

Set `archive_dir` to the downloaded official ZIPs and `clap_model_dir` to the complete local [laion/clap-htsat-unfused checkpoint](https://huggingface.co/laion/clap-htsat-unfused). Relative paths resolve from the repository root. `models` lists the seven main models; `--all` also lists A/D/F, the archived encoder E and the historical experimental implementations.

```bash
python run.py assets --list
# Download the listed official archives into archive_dir.
python run.py assets
python run.py check
python run.py test
```

`assets` verifies size/checksum; it does not download audio. Tests require neither audio nor pretrained weights. The baseline-only configuration does not require CLAP assets.

## Recreate tables without training

```bash
python run.py report --snapshot
python run.py report --snapshot --additional
```

These read included probabilities and write seven-model and additional-result tables under separate report directories. No audio, weights or retraining are needed. See [results instructions](results/README.md) for the unchanged four-baseline figures.

## Train the main seven models

Use a fresh output directory after updating source. The source/config/data fingerprint rejects reuse of incompatible runs. Prepare both `logmel` and `clap15_temporal` caches for TRAIN/VAL; add `--latents` to create E's frozen 768-dimensional inputs in the same encoder pass:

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

All configured fits must finish before TEST extraction/evaluation. For a single fit, add e.g. `train --task glassbreak --model clap_15x4_linear_max --seed 0`. Four-baseline-only runs can select `configs/baselines.json` with `RARE_SOUND_EXPERIMENT_CONFIG` and prepare only log-mel features. Optional additional-model runs use `configs/additional.json`, their global `clap3`/`clap15` caches and a separate run directory.

The projected temporal cache stores 195 x 512 vectors for B/C and zero-adapter checks. `--latents` also stores 195 x 768 frozen vectors for E before projection, in the same encoder pass. Main E needs no encoder prefix. Additional encoder-LoRA models retain the original prefix workflow. Cache kinds are distinct and protocol fingerprints reject stale inputs.

## Protocol and interpretation

- Official TRAIN/VAL/TEST are devtrain/devtest/evaltest. Glass/gunshot have 500/500/500 recordings; baby cry has 491/496/500 after the official correction. TEST is balanced per task. No new mixtures or interference are added.
- Three paired seeds (0/1/2), 360 AdamW updates, effective batch 32. Head LR 0.001, adapter LR 0.0001, weight decay 0.0001. CLAP microbatch is four recordings.
- Highest VAL AP selects the earliest best checkpoint. Accuracy and low-FPR thresholds use VAL only. Reported TEST FPR need not satisfy the VAL constraint.
- B versus C changes the head on identical frozen features; C versus E tests projection adaptation on the same temporal readout. Main E freezes the encoder and adapts both pretrained projection linear layers (rank 4, alpha 4; 9,216 adapter parameters). A/D/F retain different global inputs; archived E retains temporal inputs with encoder adaptation.
- Native models and encoder/projection adaptation use Apple MPS; small frozen CLAP heads use CPU. Logged cached-fit timings omit initial backbone extraction and are not end-to-end inference benchmarks.
- Three-seed SD measures optimization variation, not independent-source uncertainty. TEST has been examined during earlier project work; CLAP pretraining overlap has not been audited. Presence metrics are not the original event-localization leaderboard scores.

## References

[DCASE 2017 Task 2](https://dcase.community/challenge2017/task-rare-sound-event-detection), [official baseline](https://github.com/TUT-ARG/DCASE2017-baseline-system), [Lim report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Lim_204.pdf), [Phan report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf), [CLAP](https://arxiv.org/abs/2211.06687), [LoRA](https://arxiv.org/abs/2106.09685).
