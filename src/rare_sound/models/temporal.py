"""CLAP temporal readout before global pooling, with input-duration masking."""
import numpy as np
import torch
from torch import nn


def unfold_map(tokens, resolution=(8, 8), freq_ratio=4):
    """Invert the encoder's frequency/time folding in its original order."""
    batch, count, channels = tokens.shape
    height, width = resolution
    if count != height * width or height % freq_ratio:
        raise ValueError('Unexpected CLAP token geometry')
    feature_map = tokens.transpose(1, 2).contiguous().reshape(batch, channels, height, width)
    frequency_bins = height // freq_ratio
    return (feature_map.reshape(batch, channels, freq_ratio, frequency_bins, width)
            .permute(0, 1, 3, 2, 4).contiguous()
            .reshape(batch, channels, frequency_bins, freq_ratio * width))


def time_anchors():
    """Nominal centers after1001->1024 interpolation and32-fold spatial stride.

    Positions have contextual receptive fields; they are not isolated crops.
    """
    centers = (np.arange(32, dtype=np.float64) + .5) * 32 - .5
    return centers * (1000 / 1023) * .01


def valid_time_indices(duration=4.):
    if not 0 < duration <= 10:
        raise ValueError('Duration must be in (0, 10] seconds')
    indices = np.flatnonzero(time_anchors() < duration)
    if not len(indices):
        raise ValueError('No real-audio temporal anchor')
    return indices


def temporal_latents(feature_map, duration=4.):
    """Average frequency and retain real-audio anchors before projection."""
    if feature_map.ndim != 4 or feature_map.shape[2:] != (2, 32):
        raise ValueError('Expected CLAP final map [batch, channels, 2, 32]')
    indices = torch.as_tensor(valid_time_indices(duration), device=feature_map.device)
    return feature_map.mean(dim=2).index_select(2, indices).transpose(1, 2)


def project_temporal(feature_map, projection, duration=4.):
    """Use the same pretrained projection for every retained temporal anchor."""
    return nn.functional.normalize(projection(temporal_latents(feature_map, duration)), dim=-1)
