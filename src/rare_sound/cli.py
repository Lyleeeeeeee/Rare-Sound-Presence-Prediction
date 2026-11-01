"""Small entry point; heavyweight dependencies are imported only when needed."""

import argparse
from dataclasses import asdict
import importlib
import json
import os
import subprocess
import sys
from .paths import PROJECT_ROOT, load_paths, missing_assets


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Official 30s rare-sound presence workflow"
    )
    parser.add_argument("--paths", help="Local asset-path JSON file")
    parser.add_argument("--run-dir", help="Separate output directory for this run")
    parser.add_argument(
        "--device", choices=["cpu", "mps", "cuda"], help="Override compute device"
    )
    parser.add_argument(
        "command",
        choices=[
            "check",
            "assets",
            "pipeline",
            "report",
            "test",
        ],
    )
    parser.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="Arguments for the selected command"
    )
    args = parser.parse_args(argv)
    remainder = args.arguments
    if args.paths:
        os.environ["RARE_SOUND_PATHS"] = args.paths
    if args.run_dir:
        os.environ["RARE_SOUND_RUN_DIR"] = args.run_dir
    if args.device:
        os.environ["RARE_SOUND_DEVICE"] = args.device
    if args.command == "check":
        paths = load_paths()
        absent = missing_assets(paths)
        print(
            json.dumps(
                {
                    "paths": {k: str(v) for k, v in asdict(paths).items()},
                    "missing": absent,
                },
                indent=2,
            )
        )
        return 1 if absent else 0
    if args.command == "test":
        environment = os.environ.copy()
        environment["PYTHONPATH"] = (
            str(PROJECT_ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(PROJECT_ROOT / "tests"),
                "-v",
            ],
            env=environment,
        )
        return result.returncode
    module_name = args.command
    sys.argv = [f"rare_sound.{module_name}", *remainder]
    importlib.import_module(f"rare_sound.{module_name}").main()
    return 0
