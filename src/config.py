"""Config loading and reproducibility helpers."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:  # record a project-relative path so reports don't leak the local directory layout
        cfg["_config_path"] = path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        cfg["_config_path"] = path.name
    return cfg


def resolve(rel: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


_DEVICE: str | None = None


def get_device() -> str:
    """GPU first: 'cuda' if PyTorch can see a CUDA GPU, else 'cpu' (with a warning). Resolved once per process."""
    global _DEVICE
    if _DEVICE is None:
        import torch
        if torch.cuda.is_available():
            _DEVICE = "cuda"
            print(f"[device] using GPU: {torch.cuda.get_device_name(0)}", flush=True)
        else:
            _DEVICE = "cpu"
            print("[device] WARNING: no CUDA GPU visible to PyTorch, falling back to CPU (much slower). "
                  "Check the NVIDIA driver and that the cu128 torch build is installed (uv sync).", flush=True)
    return _DEVICE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is only needed from Step 3 on
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def save_json(obj, path: str | Path) -> None:
    path = resolve(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
