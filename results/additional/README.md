# Additional results: A, D, F and previous E

These comparisons are retained separately at the user's request. They are excluded from the seven-model main table and from the default training configuration.

| Model | Retained input/readout | Trainable parameters |
|---|---|---:|
| A | Frozen CLAP; three consecutive 10-second chunks; linear/max | 513 |
| D | Frozen CLAP; 15 global four-second window vectors; MLP + self-attention + max | 132,097 |
| F | Same global windows and self-attention head; final-block LoRA | 144,385 |
| Previous E | 195 temporal positions; MLP/max; final encoder query/value LoRA | 78,081 |

`summary.md`, `metrics.csv`, `predictions/`, `validation/` and `fit_logs/` contain three tasks and three independent seeds (36 selected fits). A/D reproduce their previously published scores. Previous E is an exact relocation of the main E predictions, thresholds and fit logs from commit a2730aa, under the descriptive ID `clap_15x4_encoder_lora_max`. F comes from the completed, audited `lora_selfattn_max` experiment; it was not retrained for this reorganization. The F protocol/audit/source lock are included here.

```bash
python run.py report --snapshot --additional
```

Optional fresh runs use `configs/additional.json` and a separate output directory. A needs `clap3`; D/F need `clap15`, with `--prefix` for F. Archived E also needs `clap15_temporal` for its zero-adapter check; its inputs remain `prefix15`. A/D/F remain global window features. They are not the 195-position temporal inputs now used by main B/C/E, so their difference from main C cannot be attributed solely to a context layer.
