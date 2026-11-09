# Presence-detection baselines

This folder contains the reproducible analysis artifacts for the implemented
presence-detection baselines on the official DCASE 2017 Task 2 mixtures.

## Models

- **Log-mel MLP:** five-frame context, two 50-unit ReLU/dropout layers.
- **Log-mel CNN:** three 96-channel convolutional blocks with frequency-only pooling.
- **Lim 1D-CRNN adaptation:** spectral 1D convolution followed by a two-layer backward LSTM.
- **Phan AED-Net adaptation:** time-frequency convolution, temporal convolutions, and attention pooling.

All four models use the shared 40-band Slaney log-mel frontend, clip-presence labels,
clip-level binary cross-entropy, and max or attention-based temporal aggregation as
described in `results/summary.md`. Lim and Phan are adaptations of the cited event
detection architectures, not exact replications of their original frame-supervised
setups.

## Artifacts

- `figures/training_curves.pdf`: training BCE and validation AP for Lim and Phan.
- `figures/test_metrics.pdf`: TEST class accuracy and aggregate metrics.
- `figures/low_fpr_tradeoff.pdf`: TEST recall/FPR at VAL-selected operating points.
- `figures/target_duration.pdf`: descriptive target-duration distribution.
- `plot_test_metrics.py` and `plot_low_fpr.py`: scripts used to generate the metric plots.

The complete numeric results are maintained in `results/summary.md`.
