"""Phan 2017 Table 1 DNN backbone, adapted to clip-presence supervision.

Uses the shared 40-bin log-mel frontend rather than the paper's Gammatone
features. The original binary branch's dropout is retained; clip BCE and max
pooling replace frame/timing-supervised objectives and the two-stage system.
"""
from torch import nn
from torch.nn import functional as F


class PhanDNN(nn.Module):
    """Five-frame contexts, 512/256/512 hidden units, one max-pooled logit."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(200, 512), nn.ReLU(), nn.Dropout(.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(.5),
            nn.Linear(256, 512), nn.ReLU(), nn.Dropout(.5),
            nn.Linear(512, 1),
        )

    def forward(self, features):
        context = F.pad(features.transpose(1, 2), (2, 2), mode='replicate').unfold(2, 5, 1)
        context = context.permute(0, 2, 3, 1).flatten(2)
        return self.net(context).squeeze(-1).amax(dim=1)
