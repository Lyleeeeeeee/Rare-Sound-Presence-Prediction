# Projection placement ablation for current temporal E

## Question
Does adapting the pretrained audio projection, instead of the last encoder
attention block, improve official30 recording-presence prediction with the
same temporal readout and a similar or smaller parameter budget?

## Data and fixed representation
Use unchanged official DCASE2017 Task2 devtrain/TRAIN,devtest/VAL,evaltest/TEST,
three independent binary tasks, presence labels only, same manifest and15
overlapping four-second views. The normalized final encoder map has768
channels,2 frequency bins and32 nominal temporal anchors. Average frequency
and retain only13 anchors centered within the real four seconds. Cache the
195x768 unprojected vectors per recording from the verified frozen prefix.
No onset/offset annotation, new mixtures, interference or augmentation.

## Candidate and controls
Freeze the entire encoder and the pretrained nonlinear768->512->512 audio
projection weights. Add rank4/alpha4 LoRA to projection.linear1 and linear2
only (9216 parameters). Apply the same activation, per-position L2
normalization,512->128 ReLU ->1 MLP (65793 parameters), and max logits before
sigmoid. Total75009 trainable parameters. Current E uses12288 encoder-adapter
parameters and78081 total; C uses65793. No extra context or head capacity.
Retain the audited current temporal C/E controls from the preceding run.
Unprojected vectors, temporal mask and local projection use must match C
with zero adapters, tolerance3e-6. The globally pretrained projection's new
local use is the placement hypothesis, not a proven bottleneck or novelty.

## Training
Exactly9 fits: three tasks x seeds0/1/2. Use the original360-update AdamW
engine, batch32/micro4, identical TRAIN schedules and initial MLP weights.
Head LR.001, adapter LR.0001, decay.0001. Keep the frozen base/projection in
eval mode and train only the head and low-rank matrices. Initial adapter A
uses seed20261023+seed; B is zero. Separate CPU head and differentiable MPS
projection follow the previous device policy. No warmup or learning-rate/rank
search in this experiment. Best VAL AP every24 updates selects the earliest
tie. Accuracy and VAL-FPR1%/5% thresholds retain the original rules.

## Staging and evaluation
Before fitting, verify zero-adapter parity, exact trainable scope and two-step
LoRA gradients on TRAIN examples. Extract TRAIN/VAL latents separately from
TEST. Hash source, weights, original inputs, compact-cache row mapping and
controls. Finish and freeze every fit/checkpoint before TEST extraction and
scoring. Then independently recompute VAL thresholds, selection, metrics and
TEST metrics, plus sample-order/head-initialization parity with C/E.

Report all tasks/seeds, macro accuracy/F1/AP/AUROC, paired seed gains and
recall with actual TEST FPR at VAL-selected operating points. Do not promote
a candidate based on a single seed or hide tradeoffs. TEST was inspected in
past project work, so this is exploratory follow-up. Logged fit/validation
timings exclude original full-backbone extraction and are not a controlled
end-to-end speed benchmark. Save locally; publishing a replacement depends
on evidence, rather than overwriting the verified E during this experiment.
