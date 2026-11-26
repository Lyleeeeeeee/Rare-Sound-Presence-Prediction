# Additional results: A, D and F

These existing global-readout comparisons are preserved separately at the user's request. They are excluded from the seven-model main table and from the default training configuration.

| Model | Retained input/readout | Trainable parameters |
|---|---|---:|
| A | Frozen CLAP; three consecutive 10-second chunks; linear/max | 513 |
| D | Frozen CLAP; 15 global four-second window vectors; MLP + self-attention + max | 132,097 |
| F | Same global windows and self-attention head; final-block LoRA | 144,385 |

`summary.md`, `metrics.csv`, `predictions/`, `validation/` and `fit_logs/` contain three tasks and three independent seeds (27 selected fits). A/D reproduce their previously published scores. F comes from the completed, audited `lora_selfattn_max` experiment; it was not retrained for this reorganization. The F protocol/audit/source lock are included here.

```bash
python run.py report --snapshot --additional
```

Optional fresh runs use `configs/additional.json` and a separate output directory. A needs `clap3`; D/F need `clap15`, with `--prefix` for F. These remain global window features. They are not the 195-position temporal inputs now used by main B/C/E, so their difference from main C cannot be attributed solely to a context layer.
