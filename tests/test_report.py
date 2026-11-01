"""Verify aggregation over paired seeds, not a prediction ensemble."""

import importlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class ReportTests(unittest.TestCase):
    def implementation(self):
        self.assertTrue(
            (ROOT / "src/rare_sound/report.py").is_file(),
            "The focused report module is missing",
        )
        return importlib.import_module("rare_sound.report")

    def fixture(self):
        scores = {
            "glassbreak": [0.6, 0.8],
            "gunshot": [0.8, 0.6],
            "babycry": [0.7, 0.7],
        }
        result = {}
        for task, values in scores.items():
            records = []
            for arm in ["global3", "mean15", "max15", "attention15", "lora15"]:
                seeds = [None] if arm in ["global3", "mean15"] else [0, 1]
                for seed in seeds:
                    score = 0.7 if seed is None else values[seed]
                    point = {
                        "accuracy": score,
                        "f1": score,
                        "recall": score,
                        "fpr": 0.01,
                    }
                    records.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "test_metrics": {
                                "ap": score,
                                "auc": score,
                                "operating": {
                                    "val_accuracy": point,
                                    "val1": point,
                                    "val5": point,
                                },
                            },
                        }
                    )
            result[task] = {"results": records}
        return result

    def test_macro_seed_variation_is_computed_after_averaging_classes(self):
        module = self.implementation()
        rows = module.summarize(self.fixture())
        row = next(
            r for r in rows if r["method"] == "attention15" and r["task"] == "macro"
        )
        self.assertAlmostEqual(row["accuracy"], 0.7)
        self.assertAlmostEqual(row["accuracy_sd"], 0.0)
        self.assertEqual(row["seeds"], 2)
        self.assertEqual(len(rows), 20)

    def test_missing_class_seed_is_not_silently_averaged(self):
        module = self.implementation()
        data = self.fixture()
        data["gunshot"]["results"] = [
            r
            for r in data["gunshot"]["results"]
            if not (r["arm"] == "lora15" and r["seed"] == 1)
        ]
        with self.assertRaises(ValueError):
            module.summarize(data)


if __name__ == "__main__":
    unittest.main()
