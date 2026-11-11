"""Read-only split inputs and TRAIN-only log-mel normalization."""
import numpy as np
import torch

from .dataset import rows_for, split_indices
from .features import load_features, train_normalizer


class Inputs:
    """Map global recording indices to a single complete, read-only split cache."""

    def __init__(self, task, spec, group, normalizer=None):
        kind = 'prefix15' if spec.lora else spec.features
        self.features, indices = load_features(task, kind, group)
        self.positions = {int(index): position for position, index in enumerate(indices)}
        self.normalizer = normalizer
        if spec.features == 'logmel':
            if normalizer is None:
                train = split_indices(rows_for(task), ['train'], training=True)
                mean, std = train_normalizer(self.features, [self.positions[int(i)] for i in train])
                self.normalizer = dict(mean=mean.tolist(), std=std.tolist())
            mean = np.array(self.normalizer['mean'], dtype=np.float32)
            std = np.array(self.normalizer['std'], dtype=np.float32)
            self.features = (np.array(self.features) - mean) / std

    def take(self, indices):
        positions = [self.positions[int(i)] for i in indices]
        return torch.from_numpy(np.array(self.features[positions], copy=True))
