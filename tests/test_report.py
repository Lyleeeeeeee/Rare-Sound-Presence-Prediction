"""Paired-seed summaries must reject incomplete or unexpected methods."""
import copy
import unittest

from rare_sound.models import MODEL_SPECS
from rare_sound.report import summarize


class ReportTests(unittest.TestCase):
    def fixture(self):
        data = {}
        for task, values in {'glassbreak': [.6, .8, .7], 'gunshot': [.8, .6, .7], 'babycry': [.7, .7, .7]}.items():
            records = []
            for name in MODEL_SPECS:
                for seed, score in enumerate(values):
                    point = dict(accuracy=score, f1=score, recall=score, fpr=.01)
                    records.append(dict(model=name, seed=seed, metrics=dict(ap=score, auroc=score,
                        operating=dict(accuracy=copy.copy(point), val1=copy.copy(point), val5=copy.copy(point)))))
            data[task] = dict(results=records)
        return data

    def test_macro_sd_is_computed_after_averaging_classes_per_seed(self):
        rows = summarize(self.fixture())
        self.assertEqual(len(rows), 36)
        macro = next(r for r in rows if r['model'] == 'clap_15x4_mlp_max' and r['task'] == 'macro')
        self.assertAlmostEqual(macro['accuracy'], .7)
        self.assertAlmostEqual(macro['accuracy_sd'], 0.)
        self.assertEqual(macro['seeds'], 3)

    def test_missing_seed_or_extra_model_is_rejected(self):
        data = self.fixture()
        data['gunshot']['results'].pop()
        with self.assertRaises(ValueError):
            summarize(data)
        data = self.fixture()
        data['gunshot']['results'].append(dict(model='unexpected', seed=0))
        with self.assertRaises(ValueError):
            summarize(data)
