"""Scientific contract for the opt-in Phan-DNN presence adaptation."""
import unittest

import torch
from torch import nn

from rare_sound.models import MODEL_SPECS, build_classifier


class PhanDNNTests(unittest.TestCase):
    def model(self):
        self.assertIn('phan_dnn', MODEL_SPECS, 'Phan-DNN baseline is not implemented')
        return build_classifier('phan_dnn', 0)

    def test_paper_backbone_and_presence_head_have_no_convolution_or_attention(self):
        model = self.model()
        layers = [(m.in_features, m.out_features) for m in model.modules()
                  if isinstance(m, nn.Linear)]
        self.assertEqual(layers, [(200, 512), (512, 256), (256, 512), (512, 1)])
        self.assertEqual([m.p for m in model.modules() if isinstance(m, nn.Dropout)], [.5]*3)
        self.assertFalse(any(isinstance(m, (nn.Conv1d, nn.Conv2d, nn.MultiheadAttention))
                             for m in model.modules()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 366337)

    def test_prediction_uses_five_frame_context_and_max_not_mean(self):
        model = self.model().eval()
        x = torch.randn(2, 11, 40)
        frames = torch.arange(x.shape[1])[:, None]
        neighbors = (frames + torch.arange(-2, 3)).clamp(0, x.shape[1]-1)
        contexts = x[:, neighbors, :].flatten(2)
        frame_logits = model.net(contexts).squeeze(-1)
        torch.testing.assert_close(model(x), frame_logits.amax(dim=1))
        self.assertGreater(float((model(x)-frame_logits.mean(dim=1)).abs().max().detach()), 1e-5)

    def test_full_recording_supports_one_clip_loss_and_finite_gradients(self):
        torch.set_num_threads(2)
        model = self.model()
        logits = model(torch.randn(2, 1501, 40))
        self.assertEqual(logits.shape, (2,))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.]))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
