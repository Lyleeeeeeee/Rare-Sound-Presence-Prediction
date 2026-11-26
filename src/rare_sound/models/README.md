# Model catalog

The main comparison contains four log-mel baselines and three temporal CLAP variants (B/C/E). Every model predicts one presence logit for an official 30-second recording. The three target classes are trained as independent binary tasks.

| ID | Definition | Input and aggregation | Trainable parameters |
|---|---|---|---:|
| `mlp_2017` | [dcase_mlp.py](dcase_mlp.py) | Five log-mel frames, 50/50 hidden units, max frame logit | 12,651 |
| `cnn_2017` | [dcase_cnn.py](dcase_cnn.py) | Three 96-channel convolution blocks, frequency pooling, max frame logit | 482,785 |
| `lim_1d_crnn` | [lim_crnn.py](lim_crnn.py) | Spectral convolution, two-layer backward LSTM, max frame logit | 1,518,209 |
| `phan_dnn` | [phan_dnn.py](phan_dnn.py) | Five log-mel frames, 512/256/512 hidden units, dropout 0.5, max frame logit | 366,337 |
| `clap_15x4_linear_max` (B) | [clap.py](clap.py), [temporal.py](temporal.py) | Frozen CLAP; 15 x 13 temporal vectors, shared linear/max | 513 |
| `clap_15x4_mlp_max` (C) | [clap.py](clap.py), [temporal.py](temporal.py) | Frozen CLAP; 15 x 13 temporal vectors, shared512/128/1 MLP/max | 65,793 |
| `clap_15x4_lora_max` (E) | [clap.py](clap.py), [lora.py](lora.py), [temporal.py](temporal.py) | Same temporal MLP/max as C; final CLAP query/value LoRA | 78,081 |

The log-mel models are presence-only adaptations. Shared features and clip BCE replace the original frame/timing supervision; they are not complete reproductions of leaderboard systems. Phan-DNN retains Table 1 hidden widths and background-rejection dropout from the [Phan technical report](https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf). CLAP methods use external pretraining from `laion/clap-htsat-unfused`.

Coarse CLAP chunks cover [0,10], [10,20], [20,30] seconds. Fine windows last 4 seconds, with 15 starts uniformly spanning 0 to 26 seconds, and are padded to the checkpoint's 10-second input. Self-attention keeps all window representations before max. Attention pooling is a different operation.

## Temporal readout in B, C and E

Before global pooling, the pretrained encoder's final normalized 8 x 8 token grid is reconstructed as 768 channels x 2 frequency bins x 32 temporal anchors. Average frequency only, keep the 13 anchors centered within the four real seconds, apply the original frozen 768->512->512 audio projection, and L2-normalize each vector. One shared linear layer (B) or MLP (C/E) scores all 15 x 13 = 195 vectors; max combines logits before sigmoid into one recording-presence output. No timing labels or extra trainable head parameters are introduced.

The 13 positions come from the same CLAP forward pass and have contextual receptive fields; they are not isolated short crops. Padding anchors cannot win max, but padding can still influence features inside the pretrained encoder. This changes aggregation, padding-anchor selection and local use of a globally pretrained projection together. The result does not isolate score count alone or measure onset/offset localization.

`clap15_temporal` caches 195 x 512 frozen features per recording. E reuses the exact 15 x 64 x 768 prefix preceding the final audio block and returns 195 vectors from its adapted tail. Rank 4 / alpha 4 query/value adapters add 12,288 parameters. The original global readout remains available internally for A/D/F and parity checks; B/C/E select temporal mode.

D retains its original global inputs. It is a contextual variant on those inputs, not a controlled context ablation against the updated temporal C. Previous global C/E scores are recoverable from the repository history before the temporal-readout replacement.

## Preserved additional comparisons

A (`clap_3x10_linear_max`), D (`clap_15x4_self_attention_max`) and F (`clap_15x4_lora_self_attention_max`) are defined in `ADDITIONAL_MODEL_SPECS` and excluded from the default configuration. A retains three global 10-second chunks. D/F retain 15 global four-second window vectors; F adds the same final-block LoRA to D. Their classifier parameter counts are 513 / 132,097 / 132,097; F has another 12,288 adapter parameters. Their saved results and fit logs are under `results/additional/`. Use `configs/additional.json` for a fresh optional run.

## Historical experimental methods

- `temporal_cnn_attention`, in `temporal_cnn_attention.py`: the historical custom model, with two 2-D convolutions, two temporal 1-D convolutions and attention pooling (915,906 parameters). It was previously mislabeled as a Phan adaptation. It is preserved under its actual structure and has a seeded weight/prediction regression check. Earlier aggregate scores are documented separately in `results/historical/`; they do not identify Phan-DNN.
- `phan_cnn_experimental`, in `experimental/phan_cnn.py`: the separate paper-inspired CNN topology with static/delta/acceleration images. It has no verified score in the main comparison.

`python run.py models` lists the seven main IDs; `python run.py models --all` also lists A/D/F and these historical optional methods. Use a dedicated configuration and run directory for an additional method. The default workflow never trains an optional method implicitly.

The factory retains old aliases for code compatibility: `lim_1dcrnn_2017` maps to `lim_1d_crnn`; `phan_aed_net`, `phan_aednet_2017` and `phan_inspired_2017` map to the separate experimental paper-CNN, matching the source immediately before cleanup. Use `temporal_cnn_attention` explicitly for the historical attention method. Old artifact IDs require provenance inspection because earlier revisions used the same Phan name for different architectures.
