"""Paper-aligned Phan-inspired CNN for clip-presence adaptation."""

import torch
from torch import nn
from torch.nn import functional as F


class PhanInspiredCNN(nn.Module):
    """Phan et al. DCASE CNN topology with clip-level adaptation.

    The paper uses 64x64x3 static/delta/acceleration Gammatone images and
    conv1-conv2-pool2-conv3-conv4-pool4-fc1-fc2 blocks. This implementation
    keeps that topology, resizes the repository's 40-bin log-mel windows to
    64x64, and max-pools window logits for clip BCE training.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, 3, padding=1)
        self.conv2 = nn.Conv2d(128, 128, 3, padding=1)
        self.pool2 = nn.MaxPool2d((2, 1))
        self.conv3 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.pool4 = nn.MaxPool2d((2, 2))
        self.fc1 = nn.Linear(128 * 16 * 32, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.head = nn.Linear(1024, 1)
        self.dropout = nn.Dropout(.2)

    @staticmethod
    def _images(features):
        batch, frames, bands = features.shape
        if frames < 64:
            features = F.pad(features, (0, 0, 0, 64 - frames), mode='replicate')
        windows = features.unfold(1, 64, 64).contiguous().view(-1, 64, bands)
        static = F.interpolate(windows.unsqueeze(1), size=(64, 64),
                               mode='bilinear', align_corners=False).squeeze(1)
        delta = torch.diff(static, dim=1, prepend=static[:, :1])
        acceleration = torch.diff(delta, dim=1, prepend=delta[:, :1])
        return torch.stack((static, delta, acceleration), dim=1), batch

    def forward(self, features):
        images, batch = self._images(features)
        hidden = F.relu(self.conv1(images))
        hidden = F.relu(self.conv2(hidden))
        hidden = self.dropout(self.pool2(hidden))
        hidden = F.relu(self.conv3(hidden))
        hidden = F.relu(self.conv4(hidden))
        hidden = self.dropout(self.pool4(hidden))
        hidden = hidden.flatten(1)
        hidden = self.dropout(F.relu(self.fc1(hidden)))
        hidden = self.dropout(F.relu(self.fc2(hidden)))
        return self.head(hidden).squeeze(-1).view(batch, -1).amax(dim=1)
