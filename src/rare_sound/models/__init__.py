"""Model catalog. Importing this module does not load torch or checkpoints."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    label: str
    features: str
    head: str
    chunks: int = 0
    self_attention: bool = False
    lora: bool = False


MODEL_SPECS = {
    'mlp_2017': ModelSpec('2017-style MLP (presence adaptation)', 'logmel', 'mlp'),
    'cnn_2017': ModelSpec('2017-style CNN (presence adaptation)', 'logmel', 'cnn'),
    'lim_1d_crnn': ModelSpec('Lim 1D-CRNN (presence adaptation)', 'logmel', 'lim_crnn'),
    'phan_dnn': ModelSpec('Phan-DNN (presence adaptation)', 'logmel', 'phan_dnn'),
    'clap_3x10_linear_max': ModelSpec('CLAP + linear + max, 3 x 10s', 'clap3', 'linear', 3),
    'clap_15x4_linear_max': ModelSpec('CLAP + linear + max, 15 x 4s', 'clap15', 'linear', 15),
    'clap_15x4_mlp_max': ModelSpec('CLAP + MLP + max, 15 x 4s', 'clap15', 'mlp', 15),
    'clap_15x4_self_attention_max': ModelSpec(
        'CLAP + MLP + self-attention + max', 'clap15', 'mlp', 15, self_attention=True),
    'clap_15x4_lora_max': ModelSpec('LoRA-CLAP + MLP + max', 'clap15', 'mlp', 15, lora=True),
}

EXPERIMENTAL_MODEL_SPECS = {
    'temporal_cnn_attention': ModelSpec('Custom temporal CNN + attention', 'logmel', 'temporal_cnn_attention'),
    'phan_cnn_experimental': ModelSpec('Phan-inspired CNN (experimental)', 'logmel', 'phan_cnn'),
}
AVAILABLE_MODEL_SPECS = MODEL_SPECS | EXPERIMENTAL_MODEL_SPECS

# Preserve the factory behavior of the pinned pre-cleanup source. These old IDs
# are not shown by the CLI and must not identify the historical attention score.
LEGACY_ALIASES = {
    'lim_1dcrnn_2017': 'lim_1d_crnn',
    'phan_aed_net': 'phan_cnn_experimental',
    'phan_aednet_2017': 'phan_cnn_experimental',
    'phan_inspired_2017': 'phan_cnn_experimental',
}


def build_classifier(name, seed):
    """Build a classifier with the original seeded initialization."""
    import torch

    name = LEGACY_ALIASES.get(name, name)
    if name == 'dcase_cnn_clap_gate':
        raise ValueError('dcase_cnn_clap_gate requires the fusion experiment module')
    if name not in AVAILABLE_MODEL_SPECS:
        raise ValueError(f'Unknown model: {name}')
    torch.manual_seed(seed)
    if name == 'mlp_2017':
        from .dcase_mlp import MLP
        return MLP()
    if name == 'cnn_2017':
        from .dcase_cnn import CNN
        return CNN()
    if name == 'lim_1d_crnn':
        from .lim_crnn import LimCRNN
        return LimCRNN()
    if name == 'phan_dnn':
        from .phan_dnn import PhanDNN
        return PhanDNN()
    if name == 'temporal_cnn_attention':
        from .temporal_cnn_attention import TemporalCNNAttention
        return TemporalCNNAttention()
    if name == 'phan_cnn_experimental':
        from .experimental.phan_cnn import PhanCNN
        return PhanCNN()
    from .clap import WindowClassifier
    spec = MODEL_SPECS[name]
    return WindowClassifier(spec.head, spec.self_attention, seed)

