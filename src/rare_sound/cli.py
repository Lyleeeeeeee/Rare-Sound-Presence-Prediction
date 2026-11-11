"""Small workflow entry point; --help and models do not load torch or weights."""
import argparse
from dataclasses import asdict
import importlib
import json
import os
import subprocess
import sys

from .paths import PROJECT_ROOT, load_paths, missing_assets


def main(argv=None):
    parser = argparse.ArgumentParser(description='Official30 presence prediction study')
    parser.add_argument('--paths', help='External asset-path JSON')
    parser.add_argument('--run-dir', help='Isolated output directory')
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('command', choices=['models', 'check', 'assets', 'cache', 'train',
                                          'freeze', 'evaluate', 'report', 'test'])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    for name, value in [('RARE_SOUND_PATHS', args.paths), ('RARE_SOUND_RUN_DIR', args.run_dir),
                        ('RARE_SOUND_DEVICE', args.device)]:
        if value:
            os.environ[name] = value
    if args.command == 'models':
        from .models import AVAILABLE_MODEL_SPECS, MODEL_SPECS
        if args.arguments not in ([], ['--all']):
            parser.error('models accepts only --all')
        catalog = AVAILABLE_MODEL_SPECS if args.arguments else MODEL_SPECS
        for name, spec in catalog.items():
            print(f'{name}: {spec.label}')
        return 0
    if args.command == 'check':
        paths = load_paths()
        absent = missing_assets(paths)
        print(json.dumps(dict(paths={k: str(v) for k, v in asdict(paths).items()}, missing=absent), indent=2))
        return int(bool(absent))
    if args.command == 'test':
        environment = os.environ.copy()
        for name in list(environment):
            if name.startswith('RARE_SOUND_'):
                environment.pop(name)
        environment['PYTHONPATH'] = str(PROJECT_ROOT / 'src') + os.pathsep + environment.get('PYTHONPATH', '')
        return subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s',
                               str(PROJECT_ROOT / 'tests'), '-v'], env=environment).returncode
    if args.command == 'freeze':
        from .training.checkpoints import freeze_fits
        freeze_fits()
        return 0
    modules = {'assets': 'data.assets', 'cache': 'data.features', 'train': 'training.train',
               'evaluate': 'evaluation.evaluate', 'report': 'evaluation.report'}
    module = modules[args.command]
    sys.argv = [f'rare_sound.{module}', *args.arguments]
    importlib.import_module(f'rare_sound.{module}').main()
    return 0
