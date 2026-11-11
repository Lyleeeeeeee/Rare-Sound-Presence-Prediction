# Result figures

Run from the repository root:

```bash
python -m pip install -r analysis/results/requirements.txt
python analysis/results/plot_results.py
python analysis/results/export_latex.py
```

The script reads `results/training_curves.csv` and `results/metrics.csv` and writes PDF/PNG versions of both figures under `results/figures/`.
The second command exports the two report tables to `results/latex/baseline_tables.tex`, using the same metrics CSV.

Both figures contain **MLP, CNN, Lim and Phan-DNN**. The input checks reject a missing model, incomplete checkpoint coverage or a curve with fewer than nine class/seed runs.

- Training figure: logged minibatch BCE and VAL AP; mean and sample SD over nine class/seed runs at each of 15 checkpoints. Its shaded range combines class and initialization variation and is not a confidence interval.
- TEST figure: per-class accuracy and macro accuracy/F1/AP/AUROC. Error bars show sample SD over three independent seeds; macro SD is computed after averaging classes per seed.

The plotted values come from saved records, with no curve interpolation or performance tuning. See `results/provenance/` for checks and source records.
