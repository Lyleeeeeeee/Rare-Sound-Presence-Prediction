"""The published configuration must enable exactly nine report methods."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ScopeTests(unittest.TestCase):
    def test_only_nine_models_and_three_paired_seeds_are_enabled(self):
        config = json.loads((ROOT / 'configs/official30.json').read_text())
        self.assertEqual(config['seeds'], [0, 1, 2])
        self.assertEqual(config['models'], ['mlp_2017', 'cnn_2017', 'lim_1d_crnn', 'phan_aed_net', 'clap_3x10_linear_max',
            'clap_15x4_linear_max', 'clap_15x4_mlp_max',
            'clap_15x4_self_attention_max', 'clap_15x4_lora_max'])
