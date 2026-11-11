"""LimCRNN: shared log-mel presence adaptation."""
from torch import nn
from torch.nn import functional as F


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
