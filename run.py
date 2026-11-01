"""Run from this folder without installing the project itself."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rare_sound.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
