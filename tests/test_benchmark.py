"""Data and evaluation safeguards for the official-mixture experiment."""

import importlib.util
from pathlib import Path
import unittest
import numpy as np

D = Path(__file__).resolve().parents[1] / "src/rare_sound"
import sys

sys.path.insert(0, str(D.parent))


class BenchmarkTests(unittest.TestCase):

    def implementation(self):
        path = D / "evaluation/metrics.py"
        self.assertTrue(path.exists(), "Official data/metric implementation is missing")
        spec = importlib.util.spec_from_file_location("official_benchmark", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_windows_cover_entire_clip_without_gaps(self):
        m = self.implementation()
        for count in (10, 15):
            bounds = m.window_bounds(30 * 48000, 4 * 48000, count)
            self.assertEqual(bounds[0], (0, 192000))
            self.assertEqual(bounds[-1], (1248000, 1440000))
            self.assertEqual(len(bounds), count)
            self.assertTrue(all((b - a == 192000 for a, b in bounds)))
            self.assertTrue(
                all((bounds[i + 1][0] <= bounds[i][1] for i in range(count - 1)))
            )
            wave = np.zeros(1440000, dtype=np.float32)
            wave[0], wave[-1], wave[9 * 48000] = (0.2, -0.1, 0.3)
            windows = m.slice_windows(wave, count)
            self.assertEqual(windows[0][0], 0.2)
            self.assertEqual(windows[-1][-1], -0.1)
            self.assertTrue(any((np.max(x) == 0.3 for x in windows)))

    def test_window_input_is_not_silently_truncated(self):
        m = self.implementation()
        with self.assertRaises(ValueError):
            m.slice_windows(np.zeros(480000, dtype=np.float32), 15)

    def test_clip_metrics_do_not_reuse_event_matching_scores(self):
        m = self.implementation()
        q = m.binary_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual((q["tp"], q["fp"], q["tn"], q["fn"]), (2, 1, 1, 0))
        self.assertAlmostEqual(q["accuracy"], 0.75)
        self.assertAlmostEqual(q["precision"], 2 / 3)
        self.assertAlmostEqual(q["f1"], 0.8)
        self.assertAlmostEqual(q["fpr"], 0.5)
        self.assertAlmostEqual(q["fnr"], 0)
        no = m.binary_metrics([0, 0, 1, 1], [0, 0, 0, 0])
        self.assertEqual(no["precision"], 0.0)

    def test_validation_thresholds_treat_ties_and_false_alarm_budget_correctly(self):
        m = self.implementation()
        y = np.array([0, 0, 1, 1])
        p = np.array([0.2, 0.6, 0.6, 0.9])
        threshold = m.select_threshold(y, p, target_fpr=0.0)
        q = m.binary_metrics(y, p >= threshold)
        self.assertEqual(q["fp"], 0)
        self.assertEqual(q["tp"], 1)
        self.assertAlmostEqual(m.select_threshold(y, p), 0.9)

    def test_schedule_matches_exposures_and_supports_official_500_train_clips(self):
        m = self.implementation()
        a = m.make_schedule(np.arange(500), 0, 360, 32)
        b = m.make_schedule(np.arange(500), 0, 360, 32)
        self.assertEqual(a.shape, (360, 32))
        np.testing.assert_array_equal(a, b)
        counts = np.bincount(a.reshape(-1), minlength=500)
        self.assertLessEqual(counts.max() - counts.min(), 1)

    def test_test_scoring_gate_requires_all_locked_neural_fits(self):
        m = self.implementation()
        expected = [("glassbreak", "clap_15x4_self_attention_max", 0), ("glassbreak", "clap_15x4_lora_max", 0)]
        with self.assertRaises(ValueError):
            m.require_fits(
                [dict(task="glassbreak", arm="clap_15x4_self_attention_max", seed=0, updates=360)],
                expected,
                360,
            )
        complete = [dict(task=t, arm=a, seed=s, updates=360) for t, a, s in expected]
        m.require_fits(complete, expected, 360)


if __name__ == "__main__":
    unittest.main()
