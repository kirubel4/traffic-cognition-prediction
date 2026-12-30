"""Minimal starter for sharded Chicago Traffic Tracker (sxs8-h27x) ingestion.

Refactored interface matching notebooks/01_chicago_download_and_aggregate_hourly.ipynb.
Writes raw Parquet shards to DriveSafe-ML/data/raw/ (never committed to Git).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests

SOCRATA_BASE_URL = "https://data.cityofchicago.org/resource/sxs8-h27x.json"


def fetch_window(
    start_ts: str,
    end_ts: str,
    limit: int = 50_000,
    app_token: str | None = None,
    timeout: int = 60,
) -> pd.DataFrame:
    """Fetch one time-bounded slice from the Chicago Socrata API."""
    params: dict[str, Any] = {
        "$where": f"time >= '{start_ts}' AND time < '{end_ts}'",
        "$limit": limit,
        "$order": "time ASC",
    }
    headers = {"X-App-Token": app_token} if app_token else {}
    resp = requests.get(SOCRATA_BASE_URL, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json()
    return pd.DataFrame(rows)


def save_shard(df: pd.DataFrame, raw_dir: str | Path, shard_name: str) -> Path:
    """Persist a single raw shard as Parquet under DriveSafe-ML/data/raw/."""
    out = Path(raw_dir) / f"{shard_name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out
