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
    """Clip-presence adaptation of Phan et al.'s DCASE CNN.

    Retains the paper's conv1-conv2-pool2-conv3-conv4-pool4-fc1-fc2 topology
    and static/delta/acceleration channels, while using our log-mel cache and
    clip-level BCE in place of the original frame-supervised objectives.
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
