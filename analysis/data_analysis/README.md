# Official TRAIN/VAL data analysis

This folder contains metadata-only descriptive analysis for the midway report. It does not load audio, train models, modify mixtures, add labels, or analyze TEST distributions. All text and code are in English.

## Reproduce

From the repository root, with the main project dependencies installed:

```bash
python -m pip install -r analysis/data_analysis/requirements.txt
python analysis/data_analysis/analyze.py
```

The default input is `data/official30/manifest.json`. To select another path, use `--manifest PATH`; `--out DIR` selects the output directory. The only additional plotting dependency is Matplotlib (the project already uses NumPy). No audio or pretrained weights are needed.

## Report figure

`target_duration.pdf` shows one horizontal violin per target class. `data_overview.pdf` is an identical compatibility copy for existing report figure paths. PNG previews are included.

- Pool the positive TRAIN and VAL mixtures within each class:500 glass, 500 gunshot and 490 baby-cry mixtures. TEST and negative mixtures are excluded. The original split-specific statistics remain in `summary.csv` and `summary.json`.
- Bottom axis: target duration in seconds. Top axis: the same duration as a percentage of a 30-second recording.
- Violin width shows estimated density within each class; white dots mark the exact pooled medians: 0.84 s, 0.86 s and 2.04 s, respectively.
- Density uses Scott-bandwidth Gaussian KDE, evaluated only between the observed minimum and maximum for each class. No violin extends beyond its observed durations. The maximum duration remains 5.10 s (17% of a recording).

`duration_plot.py` contains the plotting code. `analyze.py` remains the main entry point and regenerates this figure along with the descriptive statistics and optional EBR figure. The figure deliberately summarizes the pooled class distributions; use the statistics table when discussing TRAIN/VAL differences.

Run the focused population checks with:

```bash
python -m unittest discover -s analysis/data_analysis -p test_duration_plot.py -v
```

The suggested report paragraph and figure caption are in `report_snippet.tex`.

## Exact findings

| Task | TRAIN positive / total | VAL positive / total | TRAIN median duration | VAL median duration | TRAIN event-time fraction |
|---|---:|---:|---:|---:|---:|
| Glass breaking | 250 / 500 | 250 / 500 | 1.31 s | 0.70 s | 2.40% |
| Gunshot | 250 / 500 | 250 / 500 | 1.32 s | 0.76 s | 2.43% |
| Baby crying | 243 / 491 | 247 / 496 | 2.42 s | 1.72 s | 4.04% |

- All recordings are 30 seconds long. There are 2,987 TRAIN/VAL mixtures in this analysis: 1,491 TRAIN and 1,496 VAL.
- Recording-level positive fractions are 50% for glass/gunshot and approximately 49.5%--49.8% for baby crying. The classification labels are therefore close to balanced.
- Rare events are sparse in time. The final column divides the sum of annotated target durations by `30 seconds * all TRAIN recordings`, including negative recordings. It is not the average event duration or the fraction among positive clips alone.
- These are counts of mixtures, not counts of unique source recordings. They should not be interpreted as independent source samples.
- Duration and EBR annotations are used only to describe the dataset. The main prediction models use recording-level presence labels without onset/offset supervision.
- Observed duration distributions differ between TRAIN and VAL. This is a descriptive property of the provided splits, not evidence of a data-generation bug or a reason to alter the official splits.

## Optional EBR figure

`ebr_distribution.pdf` pools positive TRAIN and VAL recordings within each class. Segment widths show percentages and labels show recording counts. The three official EBR settings are -6, 0, and +6 dB. Pooled counts are:

| Task | -6 dB | 0 dB | +6 dB | Positive total |
|---|---:|---:|---:|---:|
| Glass breaking | 181 | 166 | 153 | 500 |
| Gunshot | 165 | 165 | 170 | 500 |
| Baby crying | 171 | 173 | 146 | 490 |

EBR is event-to-background ratio, not automatically the SNR of the entire 30-second recording. This plot can be placed in an appendix or omitted from a three-page main report; the three EBR conditions can be stated in prose instead.

## Files and provenance

- `analyze.py`: concise analysis and plotting code, with checks for duplicate recordings, binary labels, valid durations, and complete EBR counts.
- `summary.csv`: one row per class/split; fractions use the 0--1 scale and durations use seconds.
- `summary.json`: the same data, denominators, and the exact source-manifest SHA-256.
- `data_overview.pdf/png`: compatibility copy of the main duration figure.
- `target_duration.pdf/png`: simple class-duration violin figure.
- `duration_plot.py`: pooled density visualization and layout.
- `test_duration_plot.py`: population and class/split pooling checks.
- `ebr_distribution.pdf/png`: optional EBR figure.
- `report_snippet.tex`: a short data-analysis paragraph and figure environment; adapt the figure path to the Overleaf project.

Official task and dataset description: https://dcase.community/challenge2017/task-rare-sound-event-detection

Data source: the unchanged `data/official30/manifest.json` retained in this project. The patched baby-cry counts are preserved. Figures contain measured metadata statistics, not illustrative distributions.
