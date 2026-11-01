"""The release configuration must represent the intended five-method study."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ScopeTests(unittest.TestCase):
    def test_only_the_report_methods_are_enabled(self):
        path = ROOT / "configs/official30.json"
        self.assertTrue(path.exists(), "Focused experiment configuration is missing")
        config = json.loads(path.read_text())
        self.assertEqual(config["linear_arms"], ["global3", "mean15"])
        self.assertEqual(config["neural_arms"], ["max15", "attention15", "lora15"])
        self.assertEqual(config["clip_seconds"], 30)
        self.assertEqual(config["main_windows"], 15)
        self.assertEqual(config["seeds"], [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
