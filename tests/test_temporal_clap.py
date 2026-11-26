"""Temporal C/E: geometry, padding, unchanged capacity and cache routing."""
import importlib
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from transformers.models.clap.modeling_clap import ClapAudioEncoder

from rare_sound.models import AVAILABLE_MODEL_SPECS as MODEL_SPECS, build_classifier


class TemporalClapTests(unittest.TestCase):
    def temporal(self):
        spec = importlib.util.find_spec('rare_sound.models.temporal')
        self.assertIsNotNone(spec, 'Temporal readout module has not been integrated')
        return importlib.import_module('rare_sound.models.temporal')

    def test_b_c_e_share_the_same_temporal_cache(self):
        for name in ['clap_15x4_linear_max', 'clap_15x4_mlp_max', 'clap_15x4_lora_max']:
            spec = MODEL_SPECS[name]
            self.assertEqual(spec.features, 'clap15_temporal')
            self.assertTrue(spec.temporal_readout)
            self.assertEqual(spec.chunks, 15)
        for name in ['clap_15x4_self_attention_max']:
            self.assertEqual(MODEL_SPECS[name].features, 'clap15')
            self.assertFalse(MODEL_SPECS[name].temporal_readout)

    def test_map_order_matches_actual_hf_folding(self):
        m = self.temporal()
        ramp = (torch.arange(1001, dtype=torch.float64)/100)[None, None, :, None].expand(1, 1, 1001, 64)
        folded = ClapAudioEncoder.reshape_mel2img(SimpleNamespace(spec_size=256, freq_ratio=4), ramp)
        grid = nn.functional.avg_pool2d(folded, 32)
        restored = m.unfold_map(grid.flatten(2).transpose(1, 2), (8, 8), 4).mean(2).squeeze()
        resized = nn.functional.interpolate(ramp, (1024, 64), mode='bicubic', align_corners=True)
        expected = resized.mean(-1).reshape(32, 32).mean(1)
        torch.testing.assert_close(restored, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(m.time_anchors(), expected.numpy(), atol=2e-4)

    def test_padding_anchors_cannot_change_readout(self):
        m = self.temporal()
        self.assertEqual(m.valid_time_indices(4).tolist(), list(range(13)))
        self.assertEqual(len(m.valid_time_indices(10)), 32)
        fmap = torch.randn(2, 768, 2, 32)
        projection = nn.Linear(768, 512).requires_grad_(False)
        expected = m.project_temporal(fmap, projection)
        fmap[:, :, :, 13:] = 1e6
        torch.testing.assert_close(m.project_temporal(fmap, projection), expected, rtol=0, atol=0)
        self.assertEqual(expected.shape, (2, 13, 512))
        for duration in [0, -1, 11]:
            with self.assertRaises(ValueError):
                m.valid_time_indices(duration)

    def test_same_shared_head_scores195_positions(self):
        self.temporal()
        c = build_classifier('clap_15x4_mlp_max', 1)
        e = build_classifier('clap_15x4_lora_max', 1)
        self.assertEqual(sum(p.numel() for p in c.parameters()), 65793)
        x = torch.randn(2, 195, 512)
        torch.testing.assert_close(c(x), e(x), rtol=0, atol=0)
        nn.functional.binary_cross_entropy_with_logits(c(x), torch.tensor([0., 1.])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters()))

    def test_runner_flattens_view_and_time_without_hardcoded15(self):
        self.temporal()
        from rare_sound.models.runner import ModelRunner
        runner = ModelRunner.__new__(ModelRunner)
        runner.spec = MODEL_SPECS['clap_15x4_encoder_lora_max']
        runner.device = 'cpu'
        runner.tail = lambda prefix: torch.ones(len(prefix), 13, 512)
        from unittest.mock import patch
        with patch('rare_sound.models.runner.CFG', {'device': 'cpu'}):
            out = runner.embeddings(torch.zeros(2, 15, 64, 768))
        self.assertEqual(out.shape, (2, 195, 512))

    def test_temporal_input_keeps_original_window_schedule(self):
        self.temporal()
        from rare_sound.data.dataset import view_audio
        wave = np.arange(1440000, dtype=np.float32)
        old, new = view_audio(wave, 'clap15'), view_audio(wave, 'clap15_temporal')
        self.assertEqual(len(new), 15)
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
