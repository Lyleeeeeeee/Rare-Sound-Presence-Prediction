# Seven-model results

- `summary.md`: the main seven-model table and low-FPR operating points.
- `metrics.csv`: three per-class rows and one macro row per model, including seed SDs; values are fractions.
- `predictions/`: exact TEST recording order, labels, per-run probabilities, frozen VAL thresholds and presence metrics.
- `validation/`: exact VAL recording order, labels, per-run probabilities, selected updates and thresholds.
- `verification.json`: numerical checkpoint/frontend replay and training-path verification.
- `provenance.json`: model/task/seed mapping, source-fit and selected-checkpoint hashes, and TRAIN-order hashes.

All seven models use the same official recordings, presence labels and splits. Results average seeds 0/1/2 independently; predictions are not ensembled. Report accuracy, F1, AP and AUROC as macro averages over the three tasks. Compute SD by first averaging tasks within each seed.

The recorded runs preceded this repository refactor. These files preserve their predictions and VAL choices; cleaning did not retrain models, choose new thresholds or improve scores. The curated classifiers are checked against existing checkpoints, and the included table can be regenerated with `python run.py report --snapshot` without audio or weights.

The 2017-style MLP/CNN are presence adaptations with clip BCE and modern PyTorch training, not the original timing-supervised challenge submissions. They use a common 40-bin log-mel frontend and TRAIN-only normalization. CLAP uses external pretraining and a different internal frontend. The CNN has large gunshot seed variability at the fixed 360-update budget.

The retained coarse CLAP baseline uses max of three independently classified 10-second chunks. It does not average/renormalize features before logistic regression. The fine heads use the same checkpoint on 15 overlapping four-second windows. Self-attention retains all windows until max; LoRA is a separate adaptation with the same MLP/max head.

Low-FPR thresholds are selected on VAL at FPR <=1% or <=5%. TEST FPR can exceed the selected VAL budget, so read recall and actual TEST FPR together. The official TEST was inspected in earlier work; three optimizer seeds do not quantify uncertainty across new source recordings. These are presence metrics, not original challenge event-matching metrics.
