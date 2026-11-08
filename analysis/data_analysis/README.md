# Official TRAIN/VAL data analysis

This folder contains metadata-only descriptive analysis for the midway report. It does not load audio, train models, modify mixtures, add labels, or analyze TEST distributions. All text and code are in English.

## Reproduce

From the repository root, with the main project dependencies installed:

```bash
python -m pip install -r analysis/data_analysis/requirements.txt
python analysis/data_analysis/analyze.py
```

The default input is `data/official30/manifest.json`. To select another path, use `--manifest PATH`; `--out DIR` selects the output directory. The only additional plotting dependency is Matplotlib (the project already uses NumPy). No audio or pretrained weights are needed.

## Report figures

`data_overview.pdf` combines recording-level label balance with target-duration distributions. `target_duration.pdf` is a larger duration-focused alternative. Both have PNG previews and vector PDF exports.

The duration figure uses two scales:

1. A 30-second length reference compares a full recording with the longest observed positive TRAIN/VAL target duration: 5.10 s, or 17% of the recording. This is a length comparison, not a visualization of event onset.
2. Enlarged 0--6 second profiles show the duration distributions of glass breaking, gunshot and baby crying. TRAIN is above each baseline in navy; VAL is below in teal. Profile heights give fractions per 0.2-second bin, normalized within class/split, with the same vertical scale across groups. White dots and numeric labels mark exact sample medians.

These are empirical histograms, not smoothed density estimates. This shows the observed tails without adding artificial modes or extending the distributions beyond their data. Each of the 1,490 positive TRAIN/VAL mixtures contributes one duration. Negative mixtures and TEST data are excluded from the duration distributions.

`duration_plot.py` defines the plot layouts; `analyze.py` remains the main entry point. Reproduce the focused numerical checks with:

```bash
python -m unittest discover -s analysis/data_analysis -p test_duration_plot.py -v
```

The suggested report paragraph and updated figure caption are in `report_snippet.tex`.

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
- `data_overview.pdf/png`: combined label-balance and duration figure.
- `target_duration.pdf/png`: duration-focused figure with a 30-second reference.
- `duration_plot.py`: empirical profile and layout definitions.
- `test_duration_plot.py`: population and histogram probability checks.
- `ebr_distribution.pdf/png`: optional EBR figure.
- `report_snippet.tex`: a short data-analysis paragraph and figure environment; adapt the figure path to the Overleaf project.

Official task and dataset description: https://dcase.community/challenge2017/task-rare-sound-event-detection

Data source: the unchanged `data/official30/manifest.json` retained in this project. The patched baby-cry counts are preserved. Figures contain measured metadata statistics, not illustrative distributions.
