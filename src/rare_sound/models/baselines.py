"""Log-mel presence models used by the benchmark."""
import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    """Five neighboring log-mel frames, two50-unit layers, max frame logit."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(200, 50), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(50, 50), nn.ReLU(), nn.Dropout(.2), nn.Linear(50, 1))

    def forward(self, features):
        context = F.pad(features.transpose(1, 2), (2, 2), mode='replicate').unfold(2, 5, 1)
        context = context.permute(0, 2, 3, 1).flatten(2)
        return self.net(context).squeeze(-1).amax(dim=1)


class CNN(nn.Module):
    """Three96-channel convolutions, frequency pooling, frame MLP, max."""

    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for pool in [5, 4, 2]:
            layers.extend([
                nn.Conv2d(channels, 96, 5, padding=2),
                nn.BatchNorm2d(96, eps=1e-3, momentum=.01), nn.ReLU(),
                nn.Dropout(.25), nn.MaxPool2d((1, pool))])
            channels = 96
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(96, 96), nn.ReLU(), nn.Dropout(.25),
            nn.Linear(96, 96), nn.ReLU(), nn.Dropout(.25), nn.Linear(96, 1))
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, features):
        hidden = self.conv(features.unsqueeze(1)).squeeze(-1).transpose(1, 2)
        return self.head(hidden).squeeze(-1).amax(dim=1)


class LimCRNN(nn.Module):
    """Clip-presence adaptation of Lim et al.'s spectral CRNN.

    A narrow 1-D convolution extracts local spectral patterns independently at
    each frame.  The backward LSTM then supplies future temporal context before
    frame logits are max-pooled into the clip score.
    """

    def __init__(self):
        super().__init__()
        self.spectral = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64, eps=1e-3, momentum=.01),
            nn.ReLU(),
            nn.Dropout(.2),
        )
        self.recurrent = nn.LSTM(64 * 40, 128, num_layers=2, batch_first=True,
                                 bidirectional=False, dropout=.2)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(),
                                  nn.Dropout(.2), nn.Linear(64, 1))

    def forward(self, features):
        batch, frames, bands = features.shape
        spectral = self.spectral(features.reshape(batch * frames, 1, bands))
        spectral = spectral.reshape(batch, frames, -1)
        # Reverse the sequence so the forward LSTM is equivalent to a backward
        # recurrent model, then restore the original frame order.
        contextual, _ = self.recurrent(spectral.flip(1))
        contextual = contextual.flip(1)
        return self.head(contextual).squeeze(-1).amax(dim=1)


class PhanAEDNet(nn.Module):
    """Clip-presence adaptation of Phan et al.'s attention detector."""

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
