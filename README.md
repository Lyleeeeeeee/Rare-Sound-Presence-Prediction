# Rare Sound Presence Prediction

CMU 10-617 course project on the official DCASE 2017 Task 2 mixtures. We train three independent binary classifiers for glass breaking, gunshot and baby crying. Each input is an official 30-second recording; the target is presence, without onset/offset supervision.

## Repository map

| Location | Purpose |
|---|---|
| [src/rare_sound/models/](src/rare_sound/models/README.md) | All architectures and the model catalog |
| [src/rare_sound/data/](src/rare_sound/data/) | Audio loading, archive verification, log-mel and CLAP features |
| [src/rare_sound/training/](src/rare_sound/training/) | Clip BCE training, checkpoints and the frozen TRAIN/VAL ledger |
| [src/rare_sound/evaluation/](src/rare_sound/evaluation/) | TEST inference, metrics, thresholds and report generation |
| [data/](data/README.md) | Official recording IDs, labels and download registry |
| [configs/](configs/) | Model sets, fixed training settings and local asset paths |
| [analysis/data_analysis/](analysis/data_analysis/README.md) | TRAIN/VAL descriptive analysis |
| [analysis/results/](analysis/results/) | Scripts for the result figures |
| [results/](results/README.md) | Current tables, predictions, validation records, fit logs and figures |
| [tests/](tests/) | Data, training, evaluation and model-preservation checks |

`run.py` is the workflow entry point. Code, data manifests and results have separate locations; audio, pretrained weights, feature caches and trained checkpoints stay outside Git.

## Models and results

The main configuration contains four log-mel baselines (MLP, CNN, Lim 1D-CRNN, Phan-DNN) and five retained CLAP variants. Read the [model catalog](src/rare_sound/models/README.md) for definitions, input schedules and parameter counts.

The historical custom **Temporal CNN + attention** is preserved as an optional method under its actual architecture name. Its historical aggregate scores have a separate provenance label. The paper-inspired Phan-CNN is another optional implementation and has no verified main-table result. Neither should be confused with Phan-DNN.

```bash
python run.py models
python run.py models --all
```

The [current table](results/summary.md) is generated from saved TEST probabilities. The [baseline table](results/baselines.md) contains the four midway-report models. All main results average seeds 0/1/2; they are independent runs, not an ensemble.

## Setup and data

Use Python 3.12 and the dependency versions in `requirements.txt`:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp configs/paths.example.json configs/paths.local.json
```

Set `archive_dir` to the official downloaded ZIPs. For CLAP experiments, set `clap_model_dir` to the complete local [laion/clap-htsat-unfused checkpoint](https://huggingface.co/laion/clap-htsat-unfused). Relative paths resolve from the repository root.

```bash
python run.py assets --list
# Download the listed official archives into archive_dir.
python run.py assets
python run.py check
python run.py test
```

`assets --list` prints official URLs; `assets` verifies existing files by size/checksum. It does not download audio. `check` follows the selected configuration, so the four log-mel baselines do not require CLAP weights. See [data instructions](data/README.md). Tests require neither audio nor pretrained weights.

TRAIN/VAL/TEST are official devtrain/devtest/evaltest. Glass/gunshot have 500/500/500 recordings; baby cry has 491/496/500 after the official correction. Each TEST task has 250 positives and 250 negatives. Mixtures and splits are unchanged; no external interference is added. Timing annotations are used only for descriptive data analysis.

## Recreate tables without training

```bash
python run.py report --snapshot
```

This reads included probabilities and writes tables under `runs/official30/reports/`. It needs no audio or model weights. Figure-generation instructions are in [results/README.md](results/README.md).

## Run the four log-mel baselines

Global options go before the command. Select the baseline-only configuration and a fresh output directory:

```bash
export RARE_SOUND_EXPERIMENT_CONFIG="$PWD/configs/baselines.json"

for task in glassbreak gunshot babycry; do
  python run.py --run-dir runs/baselines --device mps cache --task "$task" --features logmel --split trainval
done

python run.py --run-dir runs/baselines --device mps train
python run.py --run-dir runs/baselines --device mps freeze

for task in glassbreak gunshot babycry; do
  python run.py --run-dir runs/baselines --device mps cache --task "$task" --features logmel --split test
done

python run.py --run-dir runs/baselines --device mps evaluate
python run.py --run-dir runs/baselines report
```

For one TRAIN/VAL fit, use e.g. `train --task glassbreak --model phan_dnn --seed 0`. Every configured fit must finish before TEST extraction/evaluation. Dedicated configurations are provided for Phan-DNN, the Lim rerun and the optional temporal CNN/attention method.

For the full nine-model configuration, unset `RARE_SOUND_EXPERIMENT_CONFIG`. Prepare `logmel`, `clap3` and `clap15` caches for all tasks; add `--prefix` to `clap15` for LoRA. Complete TRAIN/VAL fits, freeze, then prepare TEST caches and evaluate. The LoRA prefix adds about 12.3 GiB across the dataset.

## Shared protocol

- Presence BCE, 360 updates, effective batch 32; AdamW learning rate 0.001 and weight decay 0.0001. LoRA uses 0.0001. The small MLP uses microbatch 32; native log-mel models and CLAP heads use 4.
- VAL AP every 24 updates selects the checkpoint, with the earliest update breaking ties. Accuracy and low-FPR thresholds are selected on VAL only.
- Low-FPR tables report TEST recall with actual TEST FPR. A 1%/5% VAL constraint need not hold on TEST.
- Recorded hardware uses Apple MPS for native models and encoder adaptation, and CPU for small CLAP heads. CPU/CUDA are selectable; cross-device numerical equivalence is not guaranteed.
- A source/config/data fingerprint protects each run. After source changes, use a new run directory. Historical local runs retain their original source/protocol.
- Three-seed SD measures optimization variability, not uncertainty across sources. Capacity, frontend and pretraining differ. TEST has been examined during earlier project work; CLAP pretraining overlap has not been audited.

## References

[DCASE 2017 Task 2](https://dcase.community/challenge2017/task-rare-sound-event-detection), [official baseline source](https://github.com/TUT-ARG/DCASE2017-baseline-system), [Lim technical report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Lim_204.pdf), [Phan technical report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf), [CLAP](https://arxiv.org/abs/2211.06687), [LoRA](https://arxiv.org/abs/2106.09685).
