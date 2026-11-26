"""Device placement, classifier execution and optional CLAP adapter tail."""
import torch

from . import AVAILABLE_MODEL_SPECS, build_classifier
from ..runtime import CFG, PATHS


class ModelRunner:
    """CPU CLAP heads; native-device baselines; optional differentiable LoRA tail."""

    def __init__(self, name, seed):
        self.spec = AVAILABLE_MODEL_SPECS[name]
        native_logmel = self.spec.features == 'logmel' and name != 'mlp_2017'
        self.device = CFG['device'] if native_logmel else 'cpu'
        self.microbatch = CFG['cnn_microbatch_clips'] if native_logmel else (
            CFG['mlp_microbatch_clips'] if name == 'mlp_2017' else CFG['clap_microbatch_clips'])
        self.head = build_classifier(name, seed).to(self.device)
        self.tail = None
        if self.spec.lora:
            from .lora import AudioTail, load_full
            base = load_full(PATHS.clap_model_dir)
            torch.manual_seed(20261023 + seed)
            self.tail = AudioTail(base, rank=CFG['rank'], alpha=CFG['alpha'],
                                  temporal_readout=self.spec.temporal_readout).to(CFG['device']).eval()
            del base

    def embeddings(self, features):
        if self.tail is None:
            return features.to(self.device)
        encoded = self.tail(features.flatten(0, 1).to(CFG['device']))
        return encoded.reshape(len(features), -1, 512).cpu()

    def logits(self, features):
        return self.head(self.embeddings(features))

    def snapshot(self):
        return dict(head={k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
                    adapter=self.tail.adapter_state() if self.tail else None)

    def restore(self, state):
        self.head.load_state_dict(state['head'])
        if self.tail:
            self.tail.restore_adapter(state['adapter'])
