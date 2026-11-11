"""Custom temporal CNN with attention; separate from the Phan paper baselines."""
import torch
from torch import nn


class TemporalCNNAttention(nn.Module):
    """Historical custom CNN, temporal convolutions and attention pooling."""

    def __init__(self):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 5), padding=2),
            nn.BatchNorm2d(64, eps=1e-3, momentum=.01), nn.ReLU(),
            nn.Dropout2d(.2),
            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64, eps=1e-3, momentum=.01), nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(64 * 20, 128, kernel_size=5, padding=2), nn.ReLU(),
            nn.Dropout(.2), nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.attention = nn.Sequential(nn.Linear(128, 64), nn.Tanh(),
                                       nn.Linear(64, 1))
        self.head = nn.Linear(128, 1)

    def forward(self, features):
        hidden = self.frontend(features.unsqueeze(1))
        batch, channels, frames, bands = hidden.shape
        hidden = hidden.permute(0, 1, 3, 2).reshape(batch, channels * bands, frames)
        hidden = self.temporal(hidden).transpose(1, 2)
        weights = torch.softmax(self.attention(hidden).squeeze(-1), dim=1)
        pooled = (hidden * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(pooled).squeeze(-1)
