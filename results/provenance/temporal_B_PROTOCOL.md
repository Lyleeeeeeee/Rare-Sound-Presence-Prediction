# B: frozen CLAP temporal readout plus linear/max

Use the same official30 mixtures, presence labels, TRAIN/VAL/TEST splits and
cached195x512 features as the verified temporal C/E run. The user requested
this B replacement before publication. No new audio, timing supervision,
augmentation or backbone training. B uses one shared Linear(512,1),513
parameters;195 logits are max-pooled before sigmoid.

Seeds0/1/2;360 AdamW updates; batch32/micro4; head LR.001; decay.0001;
identical TRAIN sample schedules and linear-head initialization to global B.
Validate every24 updates; highest VAL AP selects the earliest best checkpoint.
Accuracy and VAL FPR<=1%/5% thresholds use the existing higher-threshold tie
rules. All nine fits must finish and be frozen before TEST scoring. TEST has
been examined before; this is an exploratory follow-up, not a new holdout.

Reuse the immutable original training engine without editing it. Keep this
experiment separate from the already frozen C/E experiment. Hash code,
manifest, TRAIN/VAL inputs and selected checkpoints. Verify metrics, thresholds,
sample orders and same-input linear predictions before publishing. No GPU or
additional CLAP extraction is necessary for this cached-head experiment.
