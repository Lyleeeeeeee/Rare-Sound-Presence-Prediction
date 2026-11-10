# Rare Sound Presence Prediction

CMU 10-617 course project: recording-level presence prediction on the official 30-second DCASE 2017 Task 2 mixtures, under limited compute.

We predict glass breaking, gunshot and baby crying as three independent binary tasks. Training uses presence labels only. The audio, official splits and provided mixtures are unchanged; event onset/offset prediction is outside this study.

## Start here

| What you want to read | Location |
|---|---|
| The default nine models and optional Phan-DNN | [`models/__init__.py`](src/rare_sound/models/__init__.py) |
| Log-mel baseline definitions (MLP, CNN, Lim CRNN, Phan AED-Net) | [`models/baselines.py`](src/rare_sound/models/baselines.py) |
| Phan-DNN presence adaptation | [`models/phan.py`](src/rare_sound/models/phan.py) |
| CLAP linear/MLP heads and window self-attention | [`models/clap.py`](src/rare_sound/models/clap.py) |
| CLAP encoder and LoRA adapters | [`models/lora.py`](src/rare_sound/models/lora.py) |
| Training loss, optimizer and VAL selection | [`train.py`](src/rare_sound/train.py) |
| Frozen TEST evaluation | [`evaluate.py`](src/rare_sound/evaluate.py) |
| Official recording list and data instructions | [`data/`](data/README.md) |
| Audio decoding and view schedules | [`data.py`](src/rare_sound/data.py) |
| Log-mel/CLAP extraction and feature caches | [`features.py`](src/rare_sound/features.py) |
| TRAIN/VAL data analysis, figures and report snippet | [`analysis/data_analysis/`](analysis/data_analysis/README.md) |
| Results and exact saved probabilities | [`results/`](results/README.md) |
| Training settings | [`configs/official30.json`](configs/official30.json) |

## Nine retained models

| Model ID | Input | Classifier and final aggregation | Trainable parameters |
|---|---|---|---:|
| `mlp_2017` | Whole-recording 40-bin log-mel | Five-frame context, two 50-unit hidden layers, max frame score | 12,651 |
| `cnn_2017` | Whole-recording 40-bin log-mel | Three convolution blocks, frame classifier, max frame score | 482,785 |
| `lim_1d_crnn` | Whole-recording 40-bin log-mel | Spectral 1-D convolution, two-layer backward LSTM, max frame score | 1,518,209 |
| `phan_aed_net` | Whole-recording 40-bin log-mel | Phan CNN blocks with static/delta/acceleration channels, window max | pending rerun |
| `clap_3x10_linear_max` | 3 consecutive 10s CLAP embeddings | One linear layer, max chunk score | 513 |
| `clap_15x4_linear_max` | 15 overlapping 4s CLAP embeddings | One linear layer, max window score | 513 |
| `clap_15x4_mlp_max` | Same fine windows | Two-layer MLP, max window score | 65,793 |
| `clap_15x4_self_attention_max` | Same fine windows | Self-attention between the MLP layers, max window score | 132,097 |
| `clap_15x4_lora_max` | Same fine windows | Same MLP/max head; encoder query/value LoRA | 78,081 |

The first four are **presence-only adaptations** of 2017 architectures. Lim and Phan follow the cited block designs, but use the repository's log-mel input and clip-level supervision rather than the original timing-supervised pipeline. CLAP uses external pretraining.

A linear head is `512 -> 1`. The MLP is `512 -> 128 -> ReLU -> 1`. The context model is `512 -> 128 -> ReLU -> residual self-attention -> 1 -> max`; it keeps all 15 windows until max. LoRA and self-attention are separate alternatives built on the same MLP/max reference. All scores pass through sigmoid after max.

Coarse chunks are `[0,10]`, `[10,20]`, `[20,30]` seconds. Fine windows are 4s long, with 15 start points uniformly spanning 0 to 26s. Short views are right-zero-padded to CLAP's 10s input. Both strategies cover the complete original recording. The checkpoint is always `laion/clap-htsat-unfused`.

## Setup

Use Python 3.12 and the tested dependency versions:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp configs/paths.example.json configs/paths.local.json
```

Set `archive_dir` to the downloaded official audio ZIPs and `clap_model_dir` to the complete local [CLAP checkpoint](https://huggingface.co/laion/clap-htsat-unfused). Relative paths resolve from this repository, not the shell's working directory. Keep audio, weights, caches and trained checkpoints outside Git.

```bash
python run.py models
python run.py assets --list
python run.py assets
python run.py check
python run.py test
```

`assets --list` prints the 14 official mixture-archive URLs. `assets` verifies existing downloads by size/checksum; it does not download or extract them. Tests need no audio or pretrained weights.

## Rebuild the saved results

No audio, checkpoint or retraining is needed to regenerate the included table:

```bash
python run.py report --snapshot
```

This writes tables under `runs/official30/reports/`. See [`results/summary.md`](results/summary.md) for the retained nine-model benchmark, three paired seeds, per-class metrics and actual TEST FPR at VAL-selected thresholds. See [`results/README.md`](results/README.md) for provenance and limitations.

## Run training and evaluation

Global options precede the command. The recorded setup used Apple MPS for the CNN/LoRA/encoder and CPU for small heads. `cpu` and `cuda` are selectable; equivalent CUDA numerical results have not been verified.

```bash
for task in glassbreak gunshot babycry; do
  python run.py --run-dir runs/main --device mps cache --task "$task" --features logmel --split trainval
  python run.py --run-dir runs/main --device mps cache --task "$task" --features clap3 --split trainval
  python run.py --run-dir runs/main --device mps cache --task "$task" --features clap15 --split trainval --prefix
done

python run.py --run-dir runs/main --device mps train
python run.py --run-dir runs/main --device mps freeze

for task in glassbreak gunshot babycry; do
  python run.py --run-dir runs/main --device mps cache --task "$task" --features logmel --split test
  python run.py --run-dir runs/main --device mps cache --task "$task" --features clap3 --split test
  python run.py --run-dir runs/main --device mps cache --task "$task" --features clap15 --split test --prefix
done

python run.py --run-dir runs/main --device mps evaluate
python run.py --run-dir runs/main report
```

`train` defaults to all 9 models x 3 tasks x 3 seeds. For one TRAIN/VAL fit, add `--task glassbreak --model lim_1d_crnn --seed 0`. Complete fits are reused; interrupted fits restart from their initial seed. TEST requires every configured fit and a frozen TRAIN/VAL artifact ledger.

`--prefix` stores the frozen input to CLAP's final audio block for exact LoRA reuse. It adds about 12.3 GiB across the full dataset. These 64 tokens per window are packed time-frequency tokens. Frozen-head experiments do not need this prefix cache; omit `--prefix` when preparing only their TRAIN/VAL features. The full nine-model workflow requires it for LoRA.

## Shared protocol and limits

- TRAIN: devtrain; VAL: devtest; TEST: evaltest. Glass/gunshot have 500/500/500 files; baby cry has 491/496/500. Each task has 250 positive and 250 negative TEST recordings.
- Seeds 0/1/2; 360 updates; batch 32 recordings; AdamW head learning rate 0.001, LoRA learning rate 0.0001, weight decay 0.0001. Clip BCE only. MLP-2017 uses microbatch 32; CNN/CLAP heads use 4.
- Validate every 24 updates; highest VAL AP chooses the checkpoint, earliest tie. VAL selects accuracy and low-FPR thresholds. No TEST-based threshold tuning.
- Mean metrics describe independent runs, not an ensemble. Three-seed SD measures optimization variability, not independent-source uncertainty. Fixed updates do not guarantee convergence; the CNN is particularly unstable on gunshot under this budget.
- Coarse/fine comparisons change window length, count, overlap and padding together. Whole-recording baseline architectures also differ in pretraining and frontend.
- The TEST split was examined during earlier project work. CLAP pretraining overlap has not been audited. Timing metadata is used only in descriptive TRAIN/VAL analysis.

## References

- [DCASE 2017 Task 2](https://dcase.community/challenge2017/task-rare-sound-event-detection) and [original baseline source](https://github.com/TUT-ARG/DCASE2017-baseline-system).
- Wu et al., [Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](https://arxiv.org/abs/2211.06687), 2022.
- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), 2021.

## Optional Phan-DNN baseline

`phan_dnn` is an additional, isolated experiment; the default configuration is unchanged. It uses the hidden widths in Table 1 of the [Phan 2017 technical report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf): `200 -> 512 -> 256 -> 512 -> 1`, with ReLU and dropout 0.5 after each hidden layer. Five adjacent 40-bin log-mel frames form each input; replicated edge frames preserve the complete recording. Maximum frame logit gives one recording logit. There are **366,337 trainable parameters**.

This is a **presence-only adaptation**, using the shared log-mel frontend and unweighted clip BCE. The paper's log-Gammatone features, timing supervision, boundary regression and two-stage inference are not reproduced. The older `phan_aed_net` is a different implementation; its score is not a Phan-DNN result, and the separate CNN variant requires its own rerun.

Use a separate run directory and the dedicated configuration:

```bash
export RARE_SOUND_EXPERIMENT_CONFIG="$PWD/configs/phan_dnn.json"
python run.py --run-dir runs/phan_dnn --device mps cache --task glassbreak --features logmel --split trainval
# Repeat cache preparation for gunshot and babycry.
python run.py --run-dir runs/phan_dnn --device mps train
python run.py --run-dir runs/phan_dnn --device mps freeze
# Prepare logmel TEST caches for all three tasks only after freeze.
python run.py --run-dir runs/phan_dnn --device mps evaluate
python run.py --run-dir runs/phan_dnn report
```

The dedicated configuration retains the shared splits, seeds 0/1/2, 360 updates, effective batch 32, AdamW and VAL-only checkpoint/threshold selection. No timing labels enter training. Every configured fit must finish before TEST evaluation. `report` summarizes only the models enabled by the selected configuration.

The completed three-seed DNN experiment, baseline comparison, saved probabilities and resource measurements are in [`results/phan_dnn/`](results/phan_dnn/README.md). These files do not replace any earlier result snapshot.
