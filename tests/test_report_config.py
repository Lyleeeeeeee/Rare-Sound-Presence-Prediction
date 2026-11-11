"""Reports must respect opt-in experiment scope, not require all registered models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReportConfigTests(unittest.TestCase):
    def test_single_baseline_configuration_selects_only_that_baseline(self):
        config = json.loads((ROOT/'configs/official30.json').read_text())
        config['models'] = ['phan_dnn']
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'experiment.json'
            path.write_text(json.dumps(config))
            environment = os.environ.copy()
            environment['PYTHONPATH'] = str(ROOT/'src')
            environment['RARE_SOUND_EXPERIMENT_CONFIG'] = str(path)
            run = subprocess.run([sys.executable, '-c',
                'import json; from rare_sound.evaluation.report import METHODS; print(json.dumps(list(METHODS)))'],
                env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), ['phan_dnn'])
