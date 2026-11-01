import importlib.util
import io
from pathlib import Path
import unittest
import numpy as np
import soundfile as sf
import torch

D = Path(__file__).resolve().parents[1] / "src/rare_sound"
import sys

sys.path.insert(0, str(D.parent))


class ModelTests(unittest.TestCase):
    def implementation(self):
        path = D / "models.py"
        self.assertTrue(path.exists(), "New benchmark model/data adapters are missing")
        spec = importlib.util.spec_from_file_location("official_models", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_max_attention_share_core_initialization_and_are_window_order_invariant(
        self,
    ):
        m = self.implementation()
        torch.manual_seed(42)
        a = m.PoolHead("max")
        torch.manual_seed(42)
        b = m.PoolHead("attention")
        for name in ["proj.0.weight", "proj.0.bias", "out.weight", "out.bias"]:
            torch.testing.assert_close(
                a.state_dict()[name], b.state_dict()[name], rtol=0, atol=0
            )
        x = torch.randn(3, 15, 512)
        for head in [a, b]:
            torch.testing.assert_close(head(x), head(x[:, torch.arange(14, -1, -1)]))
            self.assertEqual(head(x).shape, (3,))
            torch.nn.functional.binary_cross_entropy_with_logits(
                head(x), torch.tensor([0.0, 1.0, 0.0])
            ).backward()
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in head.parameters()
                )
            )

    def test_decode_preserves_all_thirty_seconds_and_downmix_amplitude(self):
        m = self.implementation()
        wave = np.full((240000, 2), [0.2, 0.4], dtype=np.float32)
        buffer = io.BytesIO()
        sf.write(buffer, wave, 8000, format="WAV", subtype="FLOAT")
        x, audit = m.decode_audio(buffer.getvalue())
        self.assertEqual(x.shape, (1440000,))
        self.assertAlmostEqual(float(x[480000:960000].mean()), 0.3, places=5)
        self.assertEqual(audit["source_sample_rate"], 8000)
        self.assertEqual(audit["source_channels"], 2)
        self.assertEqual(audit["source_frames"], 240000)

    def test_official_inclusive_endpoint_is_canonicalized_but_long_audio_rejected(self):
        m = self.implementation()
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(240001, dtype=np.float32), 8000, format="WAV")
        x, audit = m.decode_audio(buffer.getvalue())
        self.assertEqual(x.shape, (1440000,))
        self.assertEqual(audit["nominal_endpoint_sample_adjustment"], 1)
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(248000, dtype=np.float32), 8000, format="WAV")
        with self.assertRaises(ValueError):
            m.decode_audio(buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
