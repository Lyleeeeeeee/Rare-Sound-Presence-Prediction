"""MLP: shared log-mel presence adaptation."""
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
