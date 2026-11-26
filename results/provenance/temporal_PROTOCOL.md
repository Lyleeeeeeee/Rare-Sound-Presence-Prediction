# C/E dense temporal readout (2026-11-24)

## Question and data
Does retaining CLAP's final temporal map improve recording-level presence
prediction over global pooling inside each view, with frozen CLAP (C) or
last-block LoRA (E)? Use the unchanged official 30-second DCASE2017 Task2
mixtures, the existing manifest order, three independent binary tasks and the
same TRAIN/devtrain, VAL/devtest and TEST/evaltest splits. No external sounds,
new labels or event-time supervision. Only file/task/split/label reach fitting.

## Fixed input and readout
The input stays 15 four-second views with uniformly spaced starts from 0 to
26 seconds (rounded sample indices at 48kHz). Each view is right-zero-padded to
10 seconds by the same processor. Checkpoint: laion/clap-htsat-unfused, local
immutable weights, transformers4.57.6. Reuse the verified frozen prefix preceding
the final audio block, exactly as in the original E experiment.

The final normalized token grid is unfolded using the encoder's own ordering:
[batch,768,8,8] -> [batch,768,2,32]. The dense readout averages frequency only,
applies the same frozen pretrained 768->512->512 projection with its existing
activation, and L2-normalizes each vector. Select temporal positions whose
nominal centers are within the four real seconds: indices0..12 of32. Centers
account for the1001->1024 interpolation and32-fold total spatial stride.
This produces15x13=195 vectors per recording, classified by the same shared
512->128 ReLU ->1 MLP and max-pooled over logits before sigmoid.

The original C/E global controls average frequency and time before projection,
producing15 vectors. Retain the verified original runs instead of retraining
identical controls. Hash their code, fits, checkpoints, inputs and predictions;
require exact initialization and sample-order equality with the new runs.

The temporal positions have contextual receptive fields, including possible
effects of padding and other times; they are not independent0.31-second audio
crops. Masking excludes padding anchors from the final max but does not remove
padding influence inside the pretrained encoder. Shared projection was
pretrained on globally pooled features: local projection may be less semantic.
This is a readout/representation change, not merely a score-count change, and
does not establish event-time localization accuracy.

## Arms, capacity and training
- dense C: frozen CLAP temporal features; MLP+max;65,793 trainable parameters.
- dense E: identical readout and MLP+max; rank4/alpha4 query/value LoRA in the
  final audio block adds12,288 parameters (78,081 total trainable).

No new context layer, attention pooling, positions, adapter location, window
schedule or threshold rule. Seeds0/1/2, three tasks,18 new fits. Match the
original360 AdamW updates, effective batch32/micro4, deterministic sample
schedules and initial head weights, head LR.001, LoRA LR.0001, decay.0001.
The pretrained tail stays in eval mode and only adapters receive gradients.
CPU head and differentiable MPS tail transfers match the original engine.
Validate AP every24 updates; choose highest VAL AP with earliest tie.
Thresholds use highest VAL accuracy and recall maximization under VAL FPR
budgets1%/5%, with higher-threshold ties. Same budgets mean equal sample
exposure, not equal computation. Record timings without calling them full
end-to-end deployment benchmarks.

## Checks and staging
Before fitting, test actual HF temporal folding against a time ramp, padding
exclusion, unchanged head capacity/initialization, no timing access, global
prefix replay and LoRA gradients. Real-weight preflight replay tolerance3e-6;
all three tasks achieved1.49e-8 and yielded [2,195,512] dense features.
Extract separate TRAIN/VAL and TEST caches. All18 fits must complete and their
sources, input hashes, TRAIN/VAL caches and checkpoints be frozen before TEST
extraction/scoring. Fit loaders reject TEST and incomplete cache entries.

Report paired per-class/macro accuracy,F1,AP,AUROC and recall with actual TEST
FPR at VAL-selected1%/5% operating points, seeds and sample SD. Independently
recompute metrics/thresholds/selection, verify hashes and matched schedules.
The test split has been examined in earlier experiments: this is exploratory
follow-up, not a new untouched holdout. No changes after viewing TEST results.
Save locally only; original experiments, GitHub and Overleaf remain unchanged.
