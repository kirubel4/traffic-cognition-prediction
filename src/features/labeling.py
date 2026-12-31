"""Traffic congestion labeling (5-state -> native 3-state) and temporal splits."""

from __future__ import annotations

import pandas as pd

DEFAULT_VAL_START = "2023-08-04 12:00:00"
DEFAULT_TEST_START = "2023-08-18 12:00:00"

STATE_3_LABELS: dict[int, str] = {
    0: "Open",    # 5-state classes 1-2
    1: "Busy",    # 5-state class 3
    2: "Jammed",  # 5-state classes 4-5
}


def map_5state_to_3state(label_5state: pd.Series) -> pd.Series:
    """Collapse 5-state congestion labels (1..5) into native 3-state (0..2)."""
    mapping = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
    mapped = label_5state.map(mapping)
    if mapped.isna().any():
        bad = sorted(label_5state[mapped.isna()].unique().tolist())
        raise ValueError(f"Unexpected 5-state label values: {bad}")
    return mapped.astype("int32")


def make_temporal_splits(
    df: pd.DataFrame,
    time_col: str = "hour_ts",
    val_start: str = DEFAULT_VAL_START,
    test_start: str = DEFAULT_TEST_START,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame strictly forward in time (no shuffling)."""
    ts = pd.to_datetime(df[time_col])
    vs = pd.Timestamp(val_start)
    te = pd.Timestamp(test_start)
    train_df = df.loc[ts < vs].copy()
    val_df = df.loc[(ts >= vs) & (ts < te)].copy()
    test_df = df.loc[ts >= te].copy()
    return train_df, val_df, test_df
