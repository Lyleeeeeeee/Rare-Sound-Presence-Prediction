"""Resolve external assets without depending on the original directory layout."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    experiment_config: Path
    data_dir: Path
    archive_dir: Path
    clap_model_dir: Path
    run_dir: Path


def load_paths(root=PROJECT_ROOT, environ=None):
    """Resolve paths relative to the project, never relative to the shell's cwd."""
    root = Path(root).expanduser().resolve()
    environment = os.environ if environ is None else environ
    values = {
        "experiment_config": "configs/official30.json",
        "data_dir": "data/official30",
        "archive_dir": "external/official_archives",
        "clap_model_dir": "external/clap",
        "run_dir": "runs/official30",
    }
    local_file = Path(
        environment.get("RARE_SOUND_PATHS", root / "configs/paths.local.json")
    )
    if not local_file.is_absolute():
        local_file = root / local_file
    if local_file.exists():
        supplied = json.loads(local_file.read_text())
        unknown = set(supplied) - set(values)
        if unknown:
            raise ValueError(f"Unknown asset configuration fields: {sorted(unknown)}")
        values.update(supplied)
    for key in values:
        override = environment.get("RARE_SOUND_" + key.upper())
        if override:
            values[key] = override
    resolved = {}
    for key, value in values.items():
        path = Path(value).expanduser()
        resolved[key] = (path if path.is_absolute() else root / path).resolve()
    output = resolved["run_dir"]
    for key in ["data_dir", "archive_dir", "clap_model_dir"]:
        source = resolved[key]
        if output == source or output in source.parents or source in output.parents:
            raise ValueError(
                f"Run directory must not overlap input assets ({key}): {output}"
            )
    return ProjectPaths(root=root, **resolved)


def missing_assets(paths):
    """List absent inputs; this check never downloads or loads model weights."""
    expected = {
        "experiment_config": paths.experiment_config,
        "official_manifest": paths.data_dir / "manifest.json",
        "official_archives": paths.archive_dir,
        "clap_config": paths.clap_model_dir / "config.json",
        "clap_preprocessor": paths.clap_model_dir / "preprocessor_config.json",
        "clap_weights": paths.clap_model_dir / "pytorch_model.bin",
    }
    if paths.experiment_config.exists():
        from .models import AVAILABLE_MODEL_SPECS
        names = json.loads(paths.experiment_config.read_text()).get('models', [])
        specs = [AVAILABLE_MODEL_SPECS.get(name) for name in names]
        logmel_only = all(spec is not None and spec.features == 'logmel' for spec in specs)
        if logmel_only:
            expected = {name: path for name, path in expected.items() if not name.startswith('clap_')}
    return {name: str(path) for name, path in expected.items() if not path.exists()}
