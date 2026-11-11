"""Downloaded archives must be checked before creating verification markers."""

import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class AssetTests(unittest.TestCase):
    def implementation(self):
        self.assertTrue(
            (ROOT / "src/rare_sound/data/assets.py").is_file(),
            "Archive checksum utility missing",
        )
        return importlib.import_module("rare_sound.data.assets")

    def test_valid_bytes_match_declared_size_and_checksum(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.zip"
            path.write_bytes(b"official-audio")
            checksum = "md5:" + hashlib.md5(path.read_bytes()).hexdigest()
            self.assertEqual(
                module.verify_file(path, 14, checksum)["checksum"], checksum
            )

    def test_wrong_size_is_rejected_without_creating_a_marker(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.zip"
            path.write_bytes(b"partial")
            with self.assertRaises(ValueError):
                module.verify_file(path, 14, "md5:" + "0" * 32)
            self.assertFalse(path.with_suffix(".zip.verified.json").exists())

    def test_matching_size_but_wrong_bytes_are_rejected(self):
        module = self.implementation()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.zip"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                module.verify_file(path, 3, "md5:" + "0" * 32)


if __name__ == "__main__":
    unittest.main()
