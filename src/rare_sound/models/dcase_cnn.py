"""CNN: shared log-mel presence adaptation."""
from torch import nn
from torch.nn import functional as F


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
