"""Existing window-classifier architecture with a fixed pooling choice."""

import io
import math
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch import nn


class PoolHead(nn.Module):
    def __init__(self, pooling):
        super().__init__()
        if pooling not in ("max", "attention"):
            raise ValueError(pooling)
        self.proj = nn.Sequential(nn.Linear(512, 128), nn.ReLU())
        self.out = nn.Linear(128, 1)
        self.att = nn.Linear(128, 1) if pooling == "attention" else None
        self.pooling = pooling

    def forward(self, x):
        h = self.proj(x)
        logits = self.out(h).squeeze(-1)
        if self.pooling == "max":
            return logits.max(dim=1).values
        return (self.att(h).squeeze(-1).softmax(dim=1) * logits).sum(dim=1)


def decode_audio(raw):
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    adjustment = len(audio) - sr * 30
    if adjustment not in (0, 1):
        raise ValueError(
            ("Official recording is not exactly 30 seconds", audio.shape, sr)
        )
    wave = audio[: sr * 30].mean(axis=1)
    if sr != 48000:
        divisor = math.gcd(sr, 48000)
        wave = resample_poly(wave, 48000 // divisor, sr // divisor).astype(np.float32)
    if wave.shape != (1440000,) or not np.isfinite(wave).all():
        raise ValueError("Invalid decoded audio")
    return wave, dict(
        source_sample_rate=sr,
        source_channels=audio.shape[1],
        source_frames=len(audio),
        nominal_endpoint_sample_adjustment=adjustment,
    )
