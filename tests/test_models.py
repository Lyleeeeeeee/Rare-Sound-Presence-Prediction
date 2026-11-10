"""Protect the reference architectures and optional Phan-DNN baseline."""
import unittest

import torch

from rare_sound.models import MODEL_SPECS, build_classifier


class ModelTests(unittest.TestCase):
    def test_registry_contains_the_reference_and_optional_models(self):
        self.assertEqual(list(MODEL_SPECS), [
            'mlp_2017', 'cnn_2017', 'lim_1d_crnn', 'phan_aed_net',
            'clap_3x10_linear_max',
            'clap_15x4_linear_max', 'clap_15x4_mlp_max',
            'clap_15x4_self_attention_max', 'clap_15x4_lora_max',
            'phan_dnn',
        ])

    def test_classifiers_have_the_recorded_parameter_counts_and_one_clip_logit(self):
        torch.set_num_threads(2)
        counts = [12651, 482785, None, None, 513, 513, 65793, 132097, 65793, 366337]
        for (name, spec), count in zip(MODEL_SPECS.items(), counts):
            with self.subTest(model=name):
                model = build_classifier(name, 0).eval()
                if count is not None:
                    self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                x = torch.randn(2, 31, 40) if spec.features == 'logmel' else torch.randn(2, spec.chunks, 512)
                logits = model(x)
                self.assertEqual(logits.shape, (2,))
                torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.])).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_shared_mlp_weights_and_zero_context_match_exactly_at_initialization(self):
        x = torch.randn(2, 15, 512)
        for seed in [0, 1, 2]:
            base = build_classifier('clap_15x4_mlp_max', seed)
            context = build_classifier('clap_15x4_self_attention_max', seed)
            lora_head = build_classifier('clap_15x4_lora_max', seed)
            for name, value in base.state_dict().items():
                torch.testing.assert_close(value, context.state_dict()[name], rtol=0, atol=0)
                torch.testing.assert_close(value, lora_head.state_dict()[name], rtol=0, atol=0)
            torch.testing.assert_close(base(x), context(x), rtol=0, atol=0)
            torch.testing.assert_close(base(x), lora_head(x), rtol=0, atol=0)

    def test_self_attention_retains_windows_before_final_max(self):
        model = build_classifier('clap_15x4_self_attention_max', 1)
        x = torch.randn(2, 15, 512)
        torch.testing.assert_close(model(x), model(x[:, torch.arange(14, -1, -1)]))
        hidden = model.proj(x)
        other = hidden.clone()
        other[:, 1] += torch.linspace(-3, 3, 128)
        with torch.no_grad():
            torch.nn.init.eye_(model.context.attn.out_proj.weight)
        self.assertGreater(float((model.context(hidden)[:, 0] - model.context(other)[:, 0]).abs().max().detach()), 1e-5)

    def test_zero_lora_preserves_base_and_only_adapter_gets_gradients(self):
        from rare_sound.models.lora import LoRALinear
        layer = torch.nn.Linear(8, 8)
        x = torch.randn(2, 4, 8)
        expected = layer(x).detach()
        adapted = LoRALinear(layer, rank=2, alpha=2)
        torch.testing.assert_close(adapted(x), expected, rtol=0, atol=0)
        adapted(x).square().mean().backward()
        self.assertIsNone(adapted.base.weight.grad)
        self.assertGreater(float(adapted.B.grad.abs().sum()), 0)
        self.assertEqual(float(adapted.A.grad.abs().sum()), 0)

