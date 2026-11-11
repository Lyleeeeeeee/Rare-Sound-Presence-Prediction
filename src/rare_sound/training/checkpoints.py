"""Run isolation, source fingerprints and the all-model TEST gate."""
import hashlib
import json

from ..runtime import CFG, PATHS


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def lock_run():
    sources = list((PATHS.root / 'src/rare_sound').rglob('*.py'))
    sources += [PATHS.experiment_config, PATHS.data_dir / 'manifest.json']
    value = dict(config=CFG, sources={str(p.relative_to(PATHS.root)): digest(p)
                                     for p in sources if p.is_relative_to(PATHS.root)})
    value['manifest_sha256'] = digest(PATHS.data_dir / 'manifest.json')
    weights = PATHS.clap_model_dir / 'pytorch_model.bin'
    if weights.exists():
        value['clap_sha256'] = digest(weights)
    path = PATHS.run_dir / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('Run code/config/data changed; select a new --run-dir')
    if not path.exists():
        save_json(path, value)
    return value


def fit_path(task, model, seed):
    return PATHS.run_dir / 'fits' / task / f'{model}.{seed}.json'


def require_all_fits():
    records = []
    protocol_sha = digest(PATHS.run_dir / 'protocol.json')
    for task in CFG['tasks']:
        for model in CFG['models']:
            for seed in CFG['seeds']:
                path = fit_path(task, model, seed)
                if not path.exists():
                    raise ValueError(f'Finish every configured TRAIN/VAL fit before TEST: {path.name}')
                record = json.loads(path.read_text())
                if record['updates'] != CFG['optimizer_updates'] or record['protocol_sha256'] != protocol_sha:
                    raise ValueError('Fit budget/protocol mismatch')
                if digest(path.with_suffix('.pt')) != record['checkpoint_sha256']:
                    raise ValueError('Selected checkpoint changed')
                records.append(record)
    return records


def freeze_fits():
    lock_run()
    require_all_fits()
    paths = [PATHS.run_dir / 'protocol.json']
    paths += list((PATHS.run_dir / 'fits').rglob('*'))
    paths += list((PATHS.run_dir / 'cache').rglob('trainval.*'))
    value = {str(p.relative_to(PATHS.run_dir)): digest(p) for p in paths if p.is_file()}
    target = PATHS.run_dir / 'frozen_trainval.json'
    if target.exists() and json.loads(target.read_text()) != value:
        raise ValueError('Frozen TRAIN/VAL artifacts changed')
    save_json(target, value)
    print(f'Frozen {len(value)} TRAIN/VAL artifacts')


def verify_frozen():
    require_all_fits()
    path = PATHS.run_dir / 'frozen_trainval.json'
    if not path.exists():
        raise ValueError('Run freeze before TEST extraction or evaluation')
    for name, expected in json.loads(path.read_text()).items():
        if digest(PATHS.run_dir / name) != expected:
            raise ValueError(f'Frozen artifact changed: {name}')
