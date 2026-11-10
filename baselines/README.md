# Presence-detection baselines

This folder contains the reproducible analysis artifacts for the implemented
presence-detection baselines on the official DCASE 2017 Task 2 mixtures.

## Models

- **Log-mel MLP:** five-frame context, two 50-unit ReLU/dropout layers.
- **Log-mel CNN:** three 96-channel convolutional blocks with frequency-only pooling.
- **Lim 1D-CRNN adaptation:** spectral 1D convolution followed by a two-layer backward LSTM.
- **Phan AED-Net adaptation:** the paper's `conv1-conv2-pool2-conv3-conv4-pool4-fc1-fc2` CNN topology with static/delta/acceleration channels.

All four models use the shared 40-band Slaney log-mel frontend, clip-presence labels,
clip-level binary cross-entropy and clip aggregation as described in `results/summary.md`.
Phan retains the paper's CNN blocks and three-channel frame image, but uses the
repository's 40-bin log-mel input and clip BCE instead of 64-bin Gammatone features
and the original frame-level weighted/multi-task objectives.

## Artifacts

- `figures/training_curves.pdf`: training BCE and validation AP for Lim and Phan.
- `figures/test_metrics.pdf`: TEST class accuracy and aggregate metrics.
- `figures/low_fpr_tradeoff.pdf`: TEST recall/FPR at VAL-selected operating points.
- `figures/target_duration.pdf`: descriptive target-duration distribution.
- `plot_test_metrics.py` and `plot_low_fpr.py`: scripts used to generate the metric plots.

The complete numeric results are maintained in `results/summary.md`.
