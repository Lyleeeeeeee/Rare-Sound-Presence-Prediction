"""Result figures must include every baseline and complete training traces."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['mlp_2017', 'cnn_2017', 'lim_1d_crnn', 'phan_dnn']


class FigureDataTests(unittest.TestCase):
    def implementation(self):
        path = ROOT/'analysis/results/plot_results.py'
        self.assertTrue(path.exists(), 'The four-model result figure generator is missing')
        spec = importlib.util.spec_from_file_location('result_figures', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def write_fixture(self, path, models=MODELS, runs=9):
        rows = [dict(model=name, update=step, runs=runs, train_bce_mean=.4,
                     train_bce_sd=.1, val_ap_mean=.8, val_ap_sd=.05)
                for name in models for step in range(24, 361, 24)]
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_missing_lim_is_rejected(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'curves.csv'
            self.write_fixture(path, [m for m in MODELS if m != 'lim_1d_crnn'])
            with self.assertRaisesRegex(ValueError, 'lim_1d_crnn'):
                module.read_curves(path)

    def test_every_curve_requires_nine_runs_and_all_fifteen_checkpoints(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'curves.csv'
            self.write_fixture(path)
            self.assertEqual(set(module.read_curves(path)), set(MODELS))
            self.write_fixture(path, runs=8)
            with self.assertRaises(ValueError):
                module.read_curves(path)
