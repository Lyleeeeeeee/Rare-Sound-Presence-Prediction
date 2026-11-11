# Model catalog

The main comparison contains four log-mel baselines and five retained CLAP variants. Every model predicts one presence logit for an official 30-second recording. The three target classes are trained as independent binary tasks.

| ID | Definition | Input and aggregation | Trainable parameters |
|---|---|---|---:|
| `mlp_2017` | [dcase_mlp.py](dcase_mlp.py) | Five log-mel frames, 50/50 hidden units, max frame logit | 12,651 |
| `cnn_2017` | [dcase_cnn.py](dcase_cnn.py) | Three 96-channel convolution blocks, frequency pooling, max frame logit | 482,785 |
| `lim_1d_crnn` | [lim_crnn.py](lim_crnn.py) | Spectral convolution, two-layer backward LSTM, max frame logit | 1,518,209 |
| `phan_dnn` | [phan_dnn.py](phan_dnn.py) | Five log-mel frames, 512/256/512 hidden units, dropout 0.5, max frame logit | 366,337 |
| `clap_3x10_linear_max` | [clap.py](clap.py) | Frozen CLAP, three consecutive 10s chunks, linear/max | 513 |
| `clap_15x4_linear_max` | [clap.py](clap.py) | Frozen CLAP, 15 overlapping 4s windows, linear/max | 513 |
| `clap_15x4_mlp_max` | [clap.py](clap.py) | Same fine windows, 512/128/1 MLP/max | 65,793 |
| `clap_15x4_self_attention_max` | [clap.py](clap.py) | Same MLP with residual window self-attention, max | 132,097 |
| `clap_15x4_lora_max` | [clap.py](clap.py), [lora.py](lora.py) | Same MLP/max; final CLAP query/value LoRA | 78,081 |

The log-mel models are presence-only adaptations. Shared features and clip BCE replace the original frame/timing supervision; they are not complete reproductions of leaderboard systems. Phan-DNN retains Table 1 hidden widths and background-rejection dropout from the [Phan technical report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf). CLAP methods use external pretraining from `laion/clap-htsat-unfused`.

Coarse CLAP chunks cover [0,10], [10,20], [20,30] seconds. Fine windows last 4 seconds, with 15 starts uniformly spanning 0 to 26 seconds, and are padded to the checkpoint's 10-second input. Self-attention keeps all window representations before max. Attention pooling is a different operation.

## Additional methods

- `temporal_cnn_attention`, in `temporal_cnn_attention.py`: the historical custom model, with two 2-D convolutions, two temporal 1-D convolutions and attention pooling (915,906 parameters). It was previously mislabeled as a Phan adaptation. It is preserved under its actual structure and has a seeded weight/prediction regression check. Earlier aggregate scores are documented separately in `results/historical/`; they do not identify Phan-DNN.
- `phan_cnn_experimental`, in `experimental/phan_cnn.py`: the separate paper-inspired CNN topology with static/delta/acceleration images. It has no verified score in the main comparison.

`python run.py models` lists the nine main IDs; `python run.py models --all` also lists these optional methods. Use a dedicated configuration and run directory for an additional method. The default workflow never trains an optional method implicitly.

The factory retains old aliases for code compatibility: `lim_1dcrnn_2017` maps to `lim_1d_crnn`; `phan_aed_net`, `phan_aednet_2017` and `phan_inspired_2017` map to the separate experimental paper-CNN, matching the source immediately before cleanup. Use `temporal_cnn_attention` explicitly for the historical attention method. Old artifact IDs require provenance inspection because earlier revisions used the same Phan name for different architectures.
