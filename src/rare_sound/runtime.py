"""Shared immutable experiment settings and run locations."""

import json
import os
from .paths import load_paths

PATHS = load_paths()
CONFIG_PATH = PATHS.experiment_config
CFG = json.loads(CONFIG_PATH.read_text())
if os.environ.get("RARE_SOUND_DEVICE"):
    CFG["device"] = os.environ["RARE_SOUND_DEVICE"]


def mps_allocated_bytes():
    """Retain the original telemetry field; unavailable outside MPS is zero."""
    if CFG["device"] != "mps":
        return 0
    import torch

    return torch.mps.current_allocated_memory()


def mps_driver_bytes():
    if CFG["device"] != "mps":
        return 0
    import torch

    return torch.mps.driver_allocated_memory()


def empty_device_cache():
    import torch

    if CFG["device"] == "mps":
        torch.mps.empty_cache()
    elif CFG["device"].startswith("cuda"):
        torch.cuda.empty_cache()
