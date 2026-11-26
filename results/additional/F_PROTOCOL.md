# Joint LoRA + self-attention + max

## Research question
Under exactly the same official30 clip-presence setting and optimization budget, does joint encoder LoRA and cross-window self-attention improve beyond frozen CLAP+MLP+max, self-attention alone, and LoRA alone? This is an interaction/combination experiment, not an architectural novelty claim.

## Data and inputs
Unchanged official DCASE2017Task2 mixtures and splits: devtrain/TRAIN,devtest/VAL,evaltest/TEST. Three independent binary tasks. Glass and gunshot500/500/500recordings; babycry491/496/500. Reuse the exact15overlapping4-second windows (previously zero-padded to10seconds) and corresponding frozen prefixes from the same laion/clap-htsat-unfused checkpoint. No new mixture, external interference, annotation, preprocessing or extraction. Only file,task,split,label enter fit records; no onset/offset/duration/EBR supervision.

## Combined model
CLAP frozen prefix -> final audio block with rank4,alpha4 query/value LoRA -> unit512-dimensional window embeddings -> Linear512->128,ReLU -> h+MHA(LayerNorm(h)),dimension128,fourheads,dropout0,no position embeddings -> Linear128->1window logits -> max over15windows -> sigmoid.

The head is exactly the preceding selfattn_max head (132,097parameters). The encoder adapter is exactly the preceding lora_max adapter (12,288parameters). Total144,385trainable parameters. The CLAP base remains frozen/eval; LoRA and the entire head train jointly from fresh initialization. Same head seed and context-module seed as the prior self-attention arm; same LoRA A seed20261023+seed and zero B as the prior LoRA arm. Self-attention output projection starts at zero. Do not initialize from any previously trained model.

## Unchanged training and selection
Seeds0/1/2,three tasks,ninefits.360updates,batch32,microbatch4. Identical TRAIN schedules to the prior experiment. AdamW: head lr0.001,adapter lr0.0001,weight_decay0.0001. One recording-level BCE per clip. Validate every24updates; retain highest VAL AP,earliest tie. Threshold maximizes VAL accuracy,highest threshold on ties. Secondary thresholds maximize VAL recall with VAL FPR<=1%or5%. No TEST-driven changes,extra epochs or hyperparameter search.

FourCPUthreads; LoRA tail on Apple MPS,head on CPU,with differentiable transfers. Inference tail batch16,CPU head batch4,exactly as preceding. Joint gradient preflight on TRAIN must verify zero-adapter replay,initial model identity,active LoRA A/B and context branches after two optimizer steps,and no frozen-base gradients.

## Implementation and provenance
Inject the immutable preceding selfattn_max constructor into the immutable preceding LoRA training engine and redirect output/protocol functions to this new folder. The engine's internal arm key remains lora_max solely to trigger its existing adaptation path. Every report labels this new run lora_selfattn_max, and the classifier count and context state keys are audited. No change is made to preceding files or results. Wrapper,head/engine/helper sources,protocol,model,manifest/caches and references are hashed before training. All nine fits must complete and be frozen before scoring TEST.

## Evaluation
Use the identical500TESTrecordings per class. Report per-class/macro accuracy,F1,AP,AUROC and seed SD; paired per-seed changes against each of the three references,not an ensemble. Report actual TEST recall and FPR at VAL-selected operating points,not recall at a fixed TEST FPR. Preserve raw probabilities,thresholds,checkpoints,loss/VAL traces,gradient audits and timing.

References are retained seeds0/1/2from ../max_context_ablation/. Primary questions compare the combination with each single component; an additive interaction contrast may be reported descriptively as combined-selfattention-LoRA+base. Optimizer-seed variation is not source uncertainty. The same TEST has been examined in previous project work,so this is not a new untouched holdout and does not support a strong significance or generalization claim by itself. Fit time excludes old extraction and includes validation/checkpoint activity; no end-to-end latency or true peak-memory claim.

Save all artifacts locally. No new repo publication,report/slide edit,or external communication is part of this request.
