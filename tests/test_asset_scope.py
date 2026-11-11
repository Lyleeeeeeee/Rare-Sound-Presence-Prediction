"""Log-mel baseline workflows must not require unused CLAP assets."""
import json
from pathlib import Path
import tempfile
import unittest

from rare_sound.paths import ProjectPaths, missing_assets


class AssetScopeTests(unittest.TestCase):
    def test_only_models_using_clap_require_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root/'data'
            data.mkdir()
            (data/'manifest.json').write_text('[]')
            audio = root/'audio'
            audio.mkdir()
            config = root/'config.json'
            paths = ProjectPaths(root, config, data, audio, root/'absent-clap', root/'run')
            config.write_text(json.dumps({'models': ['mlp_2017', 'cnn_2017', 'lim_1d_crnn', 'phan_dnn']}))
            self.assertEqual(missing_assets(paths), {})
            config.write_text(json.dumps({'models': ['clap_3x10_linear_max']}))
            self.assertEqual(set(missing_assets(paths)), {'clap_config', 'clap_preprocessor', 'clap_weights'})
