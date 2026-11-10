"""Reference models plus opt-in experimental presence baselines."""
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
    'lim_1d_crnn': ModelSpec('Lim 1D-CRNN (clip-presence adaptation)', 'logmel', 'lim_crnn'),
    'phan_aed_net': ModelSpec('Phan AED-Net (clip-presence adaptation)', 'logmel', 'phan_aed'),
    'clap_3x10_linear_max': ModelSpec('CLAP + linear + max, 3 x 10s', 'clap3', 'linear', 3),
    'clap_15x4_linear_max': ModelSpec('CLAP + linear + max, 15 x 4s', 'clap15', 'linear', 15),
    'clap_15x4_mlp_max': ModelSpec('CLAP + MLP + max, 15 x 4s', 'clap15', 'mlp', 15),
    'clap_15x4_self_attention_max': ModelSpec(
        'CLAP + MLP + self-attention + max', 'clap15', 'mlp', 15, self_attention=True),
    'clap_15x4_lora_max': ModelSpec(
        'LoRA-CLAP + MLP + max', 'clap15', 'mlp', 15, lora=True),
    'phan_dnn': ModelSpec('Phan-DNN (presence adaptation)', 'logmel', 'phan_dnn'),
}

# These models are deliberately outside the seven-model report registry. They
# may be trained with an explicit --model argument, but cannot silently enter
# the fixed report or TEST protocol.
EXPERIMENTAL_MODEL_SPECS = {
    'lim_1dcrnn_2017': ModelSpec('Lim 1D-CRNN (presence adaptation)', 'logmel', 'lim_1dcrnn'),
    'phan_aednet_2017': ModelSpec('Phan AED-Net-time (temporal-attention adaptation)', 'logmel', 'phan_aednet'),
    'phan_inspired_2017': ModelSpec('Phan-inspired CNN (clip-presence adaptation)', 'logmel', 'phan_inspired'),
    'dcase_cnn_clap_gate': ModelSpec('DCASE CNN + CLAP gated fusion', 'fusion', 'fusion'),
}

AVAILABLE_MODEL_SPECS = MODEL_SPECS | EXPERIMENTAL_MODEL_SPECS


def build_classifier(name, seed):
    """Build the classifier with the initialization used by the recorded runs."""
    import torch
    from .baselines import CNN, LimCRNN, MLP, PhanAEDNet
    from .phan_inspired import PhanInspiredCNN
    from .clap import WindowClassifier
    from .phan import PhanDNN

    if name not in AVAILABLE_MODEL_SPECS:
        raise ValueError(f'Unknown model: {name}')
    torch.manual_seed(seed)
    if name == 'mlp_2017':
        return MLP()
    if name == 'cnn_2017':
        return CNN()
    if name == 'lim_1dcrnn_2017':
        return LimCRNN()
    if name == 'phan_aednet_2017':
        return PhanAEDNet()
    if name == 'phan_inspired_2017':
        return PhanInspiredCNN()
    if name == 'dcase_cnn_clap_gate':
        raise ValueError('dcase_cnn_clap_gate requires the fusion experiment module')
    if name == 'lim_1d_crnn':
        return LimCRNN()
    if name == 'phan_aed_net':
        return PhanAEDNet()
    if name == 'phan_dnn':
        return PhanDNN()
    spec = MODEL_SPECS[name]
    return WindowClassifier(spec.head, spec.self_attention, seed)
