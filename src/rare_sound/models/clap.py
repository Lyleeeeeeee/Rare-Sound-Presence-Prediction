"""Linear/MLP window scores, optional cross-window context, then max pooling."""
import torch
from torch import nn


class WindowContext(nn.Module):
    """Residual self-attention retains every window until the final max."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.attn = nn.MultiheadAttention(128, 4, dropout=0, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, features):
        normalized = self.norm(features)
        context = self.attn(normalized, normalized, normalized, need_weights=False)[0]
        return features + context


class WindowClassifier(nn.Module):
    """One Linear(512,1), or Linear(512,128)/ReLU/Linear(128,1)."""

    def __init__(self, head, self_attention=False, seed=0):
        super().__init__()
        if head == 'linear':
            if self_attention:
                raise ValueError('The retained context model uses the MLP projection')
            self.out = nn.Linear(512, 1)
        elif head == 'mlp':
            self.proj = nn.Sequential(nn.Linear(512, 128), nn.ReLU())
            self.out = nn.Linear(128, 1)
        else:
            raise ValueError(head)
        if self_attention:
            with torch.random.fork_rng():
                torch.manual_seed(20261107 + seed)
                self.context = WindowContext()

    def forward(self, features):
        hidden = self.proj(features) if hasattr(self, 'proj') else features
        if hasattr(self, 'context'):
            hidden = self.context(hidden)
        return self.out(hidden).squeeze(-1).max(dim=1).values
