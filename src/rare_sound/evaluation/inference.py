"""Batched recording-presence inference on cached features."""
import numpy as np
from scipy.special import expit
import torch


def predict(runner, inputs, indices):
    runner.head.eval()
    probabilities = []
    batch = 16 if runner.tail else runner.microbatch
    with torch.no_grad():
        for start in range(0, len(indices), batch):
            embedded = runner.embeddings(inputs.take(indices[start:start + batch]))
            for offset in range(0, len(embedded), runner.microbatch):
                logits = runner.head(embedded[offset:offset + runner.microbatch])
                if runner.spec.features == 'logmel':
                    probabilities.append(expit(logits.cpu().numpy()))
                else:
                    probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)
