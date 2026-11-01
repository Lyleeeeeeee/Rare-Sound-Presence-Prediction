"""The entry point must be usable before loading torch or large checkpoints."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_pipeline_help_lists_stages_without_loading_weights(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "run.py"), "pipeline", "--help"],
            cwd=tempfile.gettempdir(),
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cache-trainval", result.stdout)
        self.assertIn("evaluate", result.stdout)
        self.assertNotIn("smoke", result.stdout)

    def test_help_lists_the_workflow_without_loading_models(self):
        self.assertTrue(
            (ROOT / "run.py").is_file(),
            "The standalone workflow entry point is missing",
        )
        result = subprocess.run(
            [sys.executable, str(ROOT / "run.py"), "--help"],
            cwd=tempfile.gettempdir(),
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in [
            "check",
            "pipeline",
            "report",
            "test",
        ]:
            self.assertIn(command, result.stdout)


if __name__ == "__main__":
    unittest.main()
