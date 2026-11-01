"""LoRA initialization and gradients must survive code cleanup unchanged."""

import importlib
from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class EncoderTests(unittest.TestCase):
    def implementation(self):
        self.assertTrue(
            (ROOT / "src/rare_sound/encoder.py").exists(),
            "Portable encoder module missing",
        )
        return importlib.import_module("rare_sound.encoder")

    def test_zero_initialized_adapter_matches_frozen_linear_exactly(self):
        module = self.implementation()
        torch.manual_seed(7)
        base = torch.nn.Linear(12, 8)
        layer = module.LoRALinear(base, rank=4, alpha=4)
        x = torch.randn(3, 5, 12)
        torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)
        self.assertFalse(layer.base.weight.requires_grad)
        self.assertEqual(
            sum(p.numel() for p in layer.parameters() if p.requires_grad), 4 * (12 + 8)
        )

    def test_backward_only_updates_adapter_and_preserves_checkpoint_names(self):
        module = self.implementation()
        layer = module.LoRALinear(torch.nn.Linear(12, 8), rank=4, alpha=4)
        layer(torch.randn(3, 12)).square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertIsNotNone(layer.A.grad)
        self.assertGreater(float(layer.B.grad.norm()), 0)
        self.assertIn("A", layer.state_dict())
        self.assertIn("B", layer.state_dict())


if __name__ == "__main__":
    unittest.main()
