"""Main projection E, archived encoder E and shared temporal caches."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from rare_sound.models import MODEL_SPECS, ADDITIONAL_MODEL_SPECS

ROOT = Path(__file__).resolve().parents[1]


class ProjectionPromotionTests(unittest.TestCase):
    def projection(self):
        spec = importlib.util.find_spec('rare_sound.models.projection_lora')
        self.assertIsNotNone(spec, 'Projection adapter has not been integrated')
        from rare_sound.models.projection_lora import ProjectionTail
        return ProjectionTail

    def test_main_e_targets_projection_and_old_e_is_optional(self):
        e = MODEL_SPECS['clap_15x4_lora_max']
        self.assertEqual(getattr(e, 'lora_target', None), 'projection')
        self.assertEqual(getattr(e, 'input_features', None), 'clap15_latents')
        self.assertIn('clap_15x4_encoder_lora_max', ADDITIONAL_MODEL_SPECS)
        old = ADDITIONAL_MODEL_SPECS['clap_15x4_encoder_lora_max']
        self.assertEqual(old.lora_target, 'encoder')
        self.assertEqual(old.input_features, 'prefix15')
        self.assertEqual(e.features, old.features)

    def test_projection_zero_adapter_scope_gradients_and_restore(self):
        cls = self.projection()
        projection = nn.Sequential()
        projection.add_module('linear1', nn.Linear(768, 512))
        projection.add_module('activation', nn.ReLU())
        projection.add_module('linear2', nn.Linear(512, 512))
        projection.requires_grad_(False)
        base = SimpleNamespace(audio_projection=projection)
        x = torch.randn(2, 195, 768)
        expected = nn.functional.normalize(projection(x), dim=-1)
        tail = cls(base, rank=4, alpha=4)
        self.assertEqual(sum(p.numel() for p in tail.parameters() if p.requires_grad), 9216)
        torch.testing.assert_close(tail(x), expected, rtol=0, atol=0)
        opt = torch.optim.AdamW([p for p in tail.parameters() if p.requires_grad], lr=.0001)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            tail(x)[:, :, 0].mean().backward()
            self.assertTrue(all(p.grad is None for p in tail.parameters() if not p.requires_grad))
            if step == 1:
                self.assertTrue(any(p.grad.abs().sum() > 0 for n, p in tail.named_parameters() if n.endswith('.A')))
            opt.step()
        restored = cls(base, rank=4, alpha=4)
        restored.restore_adapter(tail.adapter_state())
        torch.testing.assert_close(restored(x), tail(x), rtol=0, atol=0)

    def test_runner_keeps195_latent_positions_for_projection(self):
        from rare_sound.models.runner import ModelRunner
        runner = ModelRunner.__new__(ModelRunner)
        runner.spec = MODEL_SPECS['clap_15x4_lora_max']
        runner.device = 'cpu'
        def project(x):
            self.assertEqual(tuple(x.shape), (2, 195, 768))
            return torch.zeros(2, 195, 512)
        runner.tail = project
        with patch('rare_sound.models.runner.CFG', {'device': 'cpu'}):
            self.assertEqual(runner.embeddings(torch.zeros(2, 195, 768)).shape, (2, 195, 512))

    def test_inputs_route_main_e_to_latents(self):
        from rare_sound.data.inputs import Inputs
        def load(task, kind, group):
            self.assertEqual(kind, 'clap15_latents')
            return np.zeros((2, 195, 768), dtype=np.float32), np.array([0, 1])
        with patch('rare_sound.data.inputs.load_features', side_effect=load):
            inputs = Inputs('glassbreak', MODEL_SPECS['clap_15x4_lora_max'], 'trainval')
        self.assertEqual(inputs.take([1]).shape, (1, 195, 768))

    def test_latent_helper_preserves_mask_before_projection(self):
        from rare_sound.models import temporal
        self.assertTrue(hasattr(temporal, 'temporal_latents'), 'Missing unprojected temporal readout')
        fmap = torch.randn(2, 768, 2, 32)
        projection = nn.Linear(768, 512).requires_grad_(False)
        latent = temporal.temporal_latents(fmap)
        self.assertEqual(latent.shape, (2, 13, 768))
        torch.testing.assert_close(nn.functional.normalize(projection(latent), dim=-1),
                                   temporal.project_temporal(fmap, projection), rtol=0, atol=0)

    def test_cache_cli_exposes_single_pass_latents_option(self):
        result = subprocess.run([sys.executable, str(ROOT/'run.py'), 'cache', '--help'],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--latents', result.stdout)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
