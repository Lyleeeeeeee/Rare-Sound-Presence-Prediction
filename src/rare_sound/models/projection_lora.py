"""Main E: frozen encoder with LoRA on the pretrained audio projection."""
import copy

import torch
from torch import nn

from .lora import LoRALinear


class ProjectionTail(nn.Module):
    def __init__(self, model, rank=4, alpha=4):
        super().__init__()
        self.projection = copy.deepcopy(model.audio_projection).requires_grad_(False)
        for name in ['linear1', 'linear2']:
            setattr(self.projection, name,
                    LoRALinear(getattr(self.projection, name), rank=rank, alpha=alpha))
        self.eval()

    def forward(self, latents):
        return nn.functional.normalize(self.projection(latents), dim=-1)

    def adapter_state(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters()
                if name.endswith('.A') or name.endswith('.B')}

    def restore_adapter(self, state):
        parameters = dict(self.named_parameters())
        if set(state) != set(self.adapter_state()):
            raise ValueError('Wrong projection adapter state')
        with torch.no_grad():
            for name, value in state.items():
                parameters[name].copy_(value.to(parameters[name].device))
