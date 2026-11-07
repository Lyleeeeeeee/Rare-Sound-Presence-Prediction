"""Exercise real training/VAL selection without audio, CLAP weights or TEST data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    def test_complete_linear_fit_uses_only_cached_trainval_and_test_gate_stays_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'data'
            cache = root / 'run/cache/glassbreak/clap3'
            data.mkdir()
            cache.mkdir(parents=True)
            rows = []
            for split, count in [('train', 8), ('val', 4), ('test', 4)]:
                for i in range(count):
                    rows.append(dict(file=f'{split}_{i}', task='glassbreak', split=split,
                                     label=i % 2, archive='unused.zip', member='unused.wav'))
            (data / 'manifest.json').write_text(json.dumps(rows))
            features = np.zeros((12, 3, 512), dtype=np.float32)
            features[:, :, 0] = np.array([2*r['label']-1 for r in rows[:12]])[:, None]
            np.save(cache / 'trainval.npy', features)
            (cache / 'trainval.json').write_text(json.dumps(dict(files=[r['file'] for r in rows[:12]])))
            paths = root / 'paths.json'
            paths.write_text(json.dumps(dict(data_dir=str(data), archive_dir=str(root/'audio'),
                                             clap_model_dir=str(root/'weights'), run_dir=str(root/'run'))))
            command = [sys.executable, str(ROOT / 'run.py'), '--paths', str(paths)]
            fit = subprocess.run(command + ['train', '--task', 'glassbreak', '--model',
                'clap_3x10_linear_max', '--seed', '0'], capture_output=True, text=True, timeout=60)
            self.assertEqual(fit.returncode, 0, fit.stderr)
            saved = json.loads((root / 'run/fits/glassbreak/clap_3x10_linear_max.0.json').read_text())
            self.assertEqual(saved['updates'], 360)
            self.assertEqual(len(saved['trace']), 15)
            self.assertEqual(len(saved['val_probabilities']), 4)
            self.assertGreaterEqual(saved['best_val_ap'], .99)
            self.assertFalse((cache / 'test.npy').exists())
            freeze = subprocess.run(command + ['freeze'], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(freeze.returncode, 0)
            self.assertIn('Finish every configured TRAIN/VAL fit', freeze.stderr)
