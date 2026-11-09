"""Portable asset resolution and protection of the original experiments."""

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class PathTests(unittest.TestCase):
    def implementation(self):
        self.assertTrue(
            (ROOT / "src/rare_sound/paths.py").is_file(),
            "The standalone project needs a portable, isolated asset configuration",
        )
        return importlib.import_module("rare_sound.paths")

    def test_defaults_keep_new_runs_separate_from_input_assets(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = module.load_paths(root, environ={})
            self.assertEqual(paths.run_dir, root / "runs/official30")
            self.assertEqual(paths.data_dir, root / "data/official30")
            self.assertFalse(
                paths.run_dir.exists(),
                "Reading config must not create or modify inputs",
            )

    def test_relative_local_paths_are_independent_of_current_directory(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "configs").mkdir()
            (root / "configs/paths.local.json").write_text(
                json.dumps({"clap_model_dir": "models/clap", "archive_dir": "audio"})
            )
            previous = Path.cwd()
            try:
                os.chdir(tempfile.gettempdir())
                paths = module.load_paths(root, environ={})
            finally:
                os.chdir(previous)
            self.assertEqual(paths.clap_model_dir, root / "models/clap")
            self.assertEqual(paths.archive_dir, root / "audio")

    def test_output_may_not_overlap_source_data_or_model_directories(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for output in ["data/official30/cache", "data", "external/clap"]:
                with self.subTest(output=output), self.assertRaises(ValueError):
                    module.load_paths(
                        root, environ={"RARE_SOUND_RUN_DIR": str(root / output)}
                    )

    def test_environment_can_select_separate_runs_without_changing_local_config(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "configs").mkdir()
            config = root / "configs/paths.local.json"
            original = json.dumps({"run_dir": "runs/first"})
            config.write_text(original)
            paths = module.load_paths(
                root, environ={"RARE_SOUND_RUN_DIR": str(root / "runs/second")}
            )
            self.assertEqual(paths.run_dir, root / "runs/second")
            self.assertEqual(config.read_text(), original)


if __name__ == "__main__":
    unittest.main()
