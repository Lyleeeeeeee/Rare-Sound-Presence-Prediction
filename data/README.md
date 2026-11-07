# Official data

`official30/manifest.json` lists the exact retained official mixture recordings, presence labels and split assignments. `official30/download_manifest.json` contains archive URLs, file sizes and checksums. No waveform files are committed.

The study uses the provided 30-second DCASE 2017 Task 2 mixtures without regeneration, external interference or custom split changes. Predict glass breaking, gunshot and baby crying as three independent presence tasks.

| Task | TRAIN/devtrain | VAL/devtest | TEST/evaltest |
|---|---:|---:|---:|
| Glass breaking | 500 | 500 | 500 |
| Gunshot | 500 | 500 | 500 |
| Baby crying | 491 | 496 | 500 |

Download the official mixture archives to the configured `archive_dir`, then run `python run.py assets` to verify them. The reader accesses individual WAV members directly from the ZIP files. The available corrected baby-cry file counts are retained consistently across all seven models.

The model loader projects each manifest row to file, task, split, label, archive and member. Onset, duration and EBR metadata remain available for `analysis/data_analysis/` and do not enter training, checkpoint selection or TEST thresholds.

The original challenge evaluates event detection with timing outputs. This repository reports recording-level presence metrics and does not reproduce those leaderboard event scores.

Sources: [development data](https://zenodo.org/records/401395), [evaluation data](https://zenodo.org/records/1160455), [task description](https://dcase.community/challenge2017/task-rare-sound-event-detection).
