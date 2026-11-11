"""Running tests must not inherit an active experiment's asset/output paths."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rare_sound.cli import main


class TestIsolationTests(unittest.TestCase):
    def test_test_command_clears_live_experiment_settings_for_its_subprocess(self):
        with patch.dict(os.environ, {'RARE_SOUND_RUN_DIR': '/unused/live-run',
                                   'RARE_SOUND_EXPERIMENT_CONFIG': '/unused/live-config'}), \
             patch('rare_sound.cli.subprocess.run', return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(main(['test']), 0)
            environment = run.call_args.kwargs['env']
            self.assertFalse('RARE_SOUND_RUN_DIR' in environment, 'Tests inherited the active run path')
            self.assertFalse('RARE_SOUND_EXPERIMENT_CONFIG' in environment, 'Tests inherited the active configuration')
