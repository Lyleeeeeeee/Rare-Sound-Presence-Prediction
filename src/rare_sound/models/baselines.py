"""Modern presence-only adaptations of the 2017 MLP/CNN structures."""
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
