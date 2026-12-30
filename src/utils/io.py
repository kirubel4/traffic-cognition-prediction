"""Lightweight I/O and memory helpers suited for free-tier Colab."""

from __future__ import annotations

import json
import resource
from pathlib import Path
from typing import Any

import pandas as pd


def get_peak_rss_mb() -> float:
    """Return process peak RSS memory usage in megabytes (Linux/Colab)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON file into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(data: dict[str, Any], path: str | Path, indent: int = 2) -> Path:
    """Write a dictionary to JSON, creating parent directories if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
    return out


def read_parquet(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet file, optionally selecting a subset of columns."""
    return pd.read_parquet(Path(path), columns=columns)


def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to Parquet, creating parent directories if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out
