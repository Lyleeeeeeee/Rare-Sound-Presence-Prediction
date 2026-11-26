"""Main BCE results and preserved A/D/F/encoder-E comparisons have independent coverage."""
import json
from pathlib import Path
import unittest

from rare_sound.models import MODEL_SPECS, ADDITIONAL_MODEL_SPECS, build_classifier
from rare_sound.evaluation.report import summarize

ROOT = Path(__file__).resolve().parents[1]


class AdditionalResultsTests(unittest.TestCase):
    def test_main_and_additional_snapshots_are_disjoint_and_complete(self):
        main, extra = {}, {}
        for task in ['glassbreak', 'gunshot', 'babycry']:
            main[task] = json.loads((ROOT/'results/predictions'/f'{task}.json').read_text())
            path = ROOT/'results/additional/predictions'/f'{task}.json'
            self.assertTrue(path.exists(), 'Additional snapshot has not been organized')
            extra[task] = json.loads(path.read_text())
            self.assertEqual(main[task]['files'], extra[task]['files'])
            self.assertEqual(main[task]['labels'], extra[task]['labels'])
            self.assertEqual({r['model'] for r in main[task]['results']}, set(MODEL_SPECS))
            self.assertEqual({r['model'] for r in extra[task]['results']}, set(ADDITIONAL_MODEL_SPECS))
        self.assertEqual(len(summarize(main)), 28)
        methods = {name: spec.label for name, spec in ADDITIONAL_MODEL_SPECS.items()}
        self.assertEqual(len(summarize(extra, methods=methods)), 16)
        with self.assertRaises(ValueError):
            summarize(extra)

    def test_additional_architectures_preserve_recorded_capacity(self):
        self.assertFalse(set(MODEL_SPECS) & set(ADDITIONAL_MODEL_SPECS))
        for name, expected in zip(ADDITIONAL_MODEL_SPECS, [513, 132097, 132097, 65793]):
            self.assertEqual(sum(p.numel() for p in build_classifier(name, 0).parameters()), expected)


if __name__ == '__main__':
    unittest.main()
