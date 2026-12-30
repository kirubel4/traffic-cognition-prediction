"""YAML configuration loader and path helpers for DriveSafe-ML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dictionary."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Load data, features, baseline, and champion model configs."""
    return {
        "data": load_yaml(CONFIGS_DIR / "data.yaml"),
        "features": load_yaml(CONFIGS_DIR / "features.yaml"),
        "model_baseline": load_yaml(CONFIGS_DIR / "model_baseline.yaml"),
        "model_st": load_yaml(CONFIGS_DIR / "model_st.yaml"),
    }


def get_drive_root(default: str = "/content/drive/MyDrive/DriveSafe-ML") -> Path:
    """Resolve the Google Drive root path from environment or default."""
    return Path(os.environ.get("DRIVESAFE_DRIVE_ROOT", default))
