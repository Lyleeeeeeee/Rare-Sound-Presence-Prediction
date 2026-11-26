"""Workflow discovery must work without audio or model weights."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_help_and_registry_are_available_from_another_directory(self):
        for arguments, expected in [(['--help'], ['cache', 'train', 'freeze', 'evaluate', 'report']),
                                    (['models'], ['mlp_2017', 'clap_15x4_linear_max', 'clap_15x4_lora_max']),
                                    (['models', '--all'], ['clap_3x10_linear_max', 'clap_15x4_self_attention_max',
                                                          'clap_15x4_lora_self_attention_max'])]:
            result = subprocess.run([sys.executable, str(ROOT / 'run.py'), *arguments],
                                    cwd=tempfile.gettempdir(), text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            for value in expected:
                self.assertIn(value, result.stdout)
