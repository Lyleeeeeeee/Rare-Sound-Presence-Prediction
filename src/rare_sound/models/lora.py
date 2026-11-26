"""True encoder LoRA on CLAP's last audio attention block, with frozen-prefix reuse."""

import copy
import math
import torch
from torch import nn
from transformers import ClapModel
from .temporal import temporal_latents, unfold_map


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=4, dropout=0.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device)
        )
        self.B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return (
            self.base(x)
            + torch.nn.functional.linear(
                torch.nn.functional.linear(self.dropout(x), self.A), self.B
            )
            * self.scale
        )


def load_full(path):
    model = (
        ClapModel.from_pretrained(path, local_files_only=True)
        .eval()
        .requires_grad_(False)
    )
    # Text modules are unused; release their in-memory weights, not checkpoint files.
    model.text_model = None
    model.text_projection = None
    return model


def full_with_prefix(model, inputs, temporal_readout=False, return_latents=False):
    if return_latents and not temporal_readout:
        raise ValueError('Unprojected latents require temporal readout')
    captured = {}
    block = model.audio_model.audio_encoder.layers[3].blocks[1]

    def hook(module, args):
        captured.update(prefix=args[0].detach().clone(), dimensions=tuple(args[1]))

    handle = block.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            if temporal_readout:
                outputs = model.audio_model(**inputs)
                latents = temporal_latents(outputs.last_hidden_state)
                features = nn.functional.normalize(model.audio_projection(latents), dim=-1)
            else:
                features = model.get_audio_features(**inputs)
    finally:
        handle.remove()
    result = (captured["prefix"], features, captured["dimensions"])
    return (*result, latents) if return_latents else result


class AudioTail(nn.Module):
    def __init__(self, model, rank=4, alpha=4, enable_lora=True, dropout=0.0,
                 temporal_readout=False):
        super().__init__()
        enc = model.audio_model.audio_encoder
        self.block = copy.deepcopy(enc.layers[3].blocks[1])
        self.norm = copy.deepcopy(enc.norm)
        self.projection = copy.deepcopy(model.audio_projection)
        self.pool = copy.deepcopy(enc.avgpool)
        self.resolution = tuple(enc.input_resolutions[-1])
        self.freq_ratio = enc.freq_ratio
        self.temporal_readout = temporal_readout
        self.requires_grad_(False)
        if enable_lora:
            for name in ["query", "value"]:
                module = self.block.attention.self
                setattr(
                    module,
                    name,
                    LoRALinear(getattr(module, name), rank, alpha, dropout=dropout),
                )
        self.eval()

    def feature_map(self, prefix):
        h = self.norm(self.block(prefix, self.resolution)[0])
        return unfold_map(h, self.resolution, self.freq_ratio)

    def forward(self, prefix):
        h = self.feature_map(prefix)
        if self.temporal_readout:
            return nn.functional.normalize(self.projection(temporal_latents(h)), dim=-1)
        latent = self.pool(torch.flatten(h, 2)).flatten(1)
        return torch.nn.functional.normalize(self.projection(latent), dim=-1)

    def set_adapter_training(self, enabled):
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.dropout.train(enabled)

    def adapter_state(self):
        return {
            n: p.detach().cpu().clone()
            for n, p in self.named_parameters()
            if n.endswith(".A") or n.endswith(".B")
        }

    def restore_adapter(self, state):
        params = dict(self.named_parameters())
        with torch.no_grad():
            for n, v in state.items():
                params[n].copy_(v.to(params[n].device))
