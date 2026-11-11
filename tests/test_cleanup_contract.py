"""Protect the public model catalog and the renamed historical method."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

from rare_sound.models import build_classifier

ROOT = Path(__file__).resolve().parents[1]


class CleanupContractTests(unittest.TestCase):
    def test_lora_runner_can_use_a_tail_without_loading_external_weights(self):
        from rare_sound.runtime import CFG
        from rare_sound.training.train import ModelRunner

        class FakeTail(torch.nn.Module):
            def forward(self, features):
                return torch.zeros(len(features), 512)

        with patch.dict(CFG, device='cpu'), \
             patch('rare_sound.models.lora.load_full', return_value=torch.nn.Identity()), \
             patch('rare_sound.models.lora.AudioTail', return_value=FakeTail()):
            runner = ModelRunner('clap_15x4_lora_max', 0)
            logits = runner.logits(torch.zeros(2, 15, 64, 768))
            self.assertEqual(logits.shape, (2,))
            self.assertTrue(torch.isfinite(logits).all())

    def test_cli_catalog_lists_the_nine_reproducible_comparisons(self):
        result = subprocess.run([sys.executable, str(ROOT/'run.py'), 'models'],
                                capture_output=True, text=True, check=True)
        names = [line.split(':', 1)[0] for line in result.stdout.splitlines() if ':' in line]
        self.assertEqual(names, ['mlp_2017', 'cnn_2017', 'lim_1d_crnn', 'phan_dnn',
                         'clap_3x10_linear_max', 'clap_15x4_linear_max',
                         'clap_15x4_mlp_max', 'clap_15x4_self_attention_max',
                         'clap_15x4_lora_max'])

    def test_descriptive_legacy_name_preserves_original_weights_and_predictions(self):
        expected = json.loads((ROOT/'tests/fixtures/temporal_cnn_attention.json').read_text())
        torch.set_num_threads(2)
        model = build_classifier('temporal_cnn_attention', expected['seed']).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), expected['parameters'])
        hasher = hashlib.sha256()
        for name, value in model.state_dict().items():
            hasher.update(name.encode())
            hasher.update(value.detach().cpu().numpy().tobytes())
        self.assertEqual(hasher.hexdigest(), expected['state_sha256'])
        x = torch.linspace(-2, 2, 2*31*40).reshape(2, 31, 40)
        with torch.no_grad():
            actual = model(x)
        torch.testing.assert_close(actual, torch.tensor(expected['logits']), rtol=0, atol=1e-7)
