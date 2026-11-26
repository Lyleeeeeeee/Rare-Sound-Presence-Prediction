# Main results

The main snapshot contains four log-mel baselines and the temporal versions of B/C/E: seven models, three tasks, seeds 0/1/2, and 63 selected fits. [Additional results](additional/README.md) are stored separately and do not appear in the main table.

- `summary.md` and `metrics.csv`: main accuracy, F1, AP, AUROC and low-FPR results.
- `baselines.md`: the four midway-report baselines; their results are unchanged.
- `predictions/` and `validation/`: matched recording IDs, labels, probabilities, VAL thresholds and selected updates for the seven main models.
- `fit_logs/<model>/`: all 63 main selected-fit records.
- `provenance/`: source revisions, experiment protocols, input/checkpoint hashes and integration audits.
- `figures/`, `latex/`, `training_curves.csv`: the unchanged four-baseline figures, tables and training traces.
- `historical/`: explicitly labeled earlier aggregates for unrelated historical methods.

```bash
python run.py report --snapshot
python run.py report --snapshot --additional
python analysis/results/plot_results.py
python analysis/results/export_latex.py
```

Both report commands recompute tables from their respective saved probabilities; no audio, weights or training are needed. Main and additional model/seed coverage are checked independently. Figure scripts continue to show the four log-mel baselines.

B/C/E share 195 temporal positions from the same 15 four-second views. B has one shared linear layer; C has a shared MLP; E adapts the pretrained projection after the fully frozen encoder. The previous encoder-LoRA E is preserved separately under `clap_15x4_encoder_lora_max`. No timing labels or external interference enter training. Older global-readout B/C/E are preserved in Git history.

The temporal C/E integration audit replays all 18 selected checkpoints and checks fresh raw-audio cache parity. B and the optional F are checked in the earlier revised integration audit. `projection_integration.json` checks real single-pass projected/latent caches and all18 selected new/archived E checkpoints. Predictions and VAL-selected thresholds are independently audited for both folders. The copied original protocols describe their historical experiment scope; repository integration was requested afterward.

All scores average independent seeds, not an ensemble. Macro SD first averages classes within each seed. VAL1/VAL5 thresholds target at most 1%/5% VAL FPR; tables show actual TEST recall/FPR. These constraints need not transfer to TEST. TEST has been examined previously, and these course-project experiments do not establish uncertainty across new recording sources. Logged fit timers exclude initial full-backbone extraction and may overlap across processes or cross local pause/resume.

Main E is now 92.60 +/- 0.80% accuracy (AP 97.92%), while archived E remains 92.13 +/- 0.53%. Paired accuracy differences are +1.67,+0.67,-0.93pp. All seeds and this instability are retained in provenance; promotion does not imply a reliable improvement across seeds. Main and additional snapshots contain 63 and 36 selected fits respectively.
