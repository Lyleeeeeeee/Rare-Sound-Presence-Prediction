# Official data

`official30/manifest.json` lists the exact retained official mixture recordings, presence labels and split assignments. `official30/download_manifest.json` contains archive URLs, file sizes and checksums. No waveform files are committed.

The study uses the provided 30-second DCASE 2017 Task 2 mixtures without regeneration, external interference or custom split changes. Predict glass breaking, gunshot and baby crying as three independent presence tasks.

| Task | TRAIN/devtrain | VAL/devtest | TEST/evaltest |
|---|---:|---:|---:|
| Glass breaking | 500 | 500 | 500 |
| Gunshot | 500 | 500 | 500 |
| Baby crying | 491 | 496 | 500 |

Download the official mixture archives to the configured `archive_dir`, then run `python run.py assets` to verify them. The reader accesses individual WAV members directly from the ZIP files. The corrected baby-cry file counts are retained consistently across all models.

The model loader projects each manifest row to file, task, split, label, archive and member. Onset, duration and EBR metadata remain available for `analysis/data_analysis/` and do not enter training, checkpoint selection or TEST thresholds.

CLAP cache types are separate: `clap3` has 3 global embeddings, `clap15` has 15 global embeddings, and `clap15_temporal` has 195 temporal embeddings. The last two use identical 15 overlapping four-second audio views and zero-padding. Temporal masking depends only on input duration. `--prefix` for `clap15_temporal` also stores the original 15x64x768 frozen prefix used by E.

The original challenge evaluates event detection with timing outputs. This repository reports recording-level presence metrics and does not reproduce those leaderboard event scores.

Sources: [development data](https://zenodo.org/records/401395), [evaluation data](https://zenodo.org/records/1160455), [task description](https://dcase.community/challenge2017/task-rare-sound-event-detection).

Main projection E uses `clap15_latents` (195 x 768). Run `cache --features clap15_temporal --latents` to generate this and the projected 195 x 512 reference in one encoder pass. B/C read the projected cache; E learns low-rank changes to the pretrained projection from frozen latents. Additional encoder-LoRA models still use `prefix15`.
