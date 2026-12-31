"""Aggregate raw 10-minute segment pings into hourly rows preserving null speeds."""

from __future__ import annotations

import pandas as pd


def aggregate_to_hourly(
    raw_df: pd.DataFrame,
    time_col: str = "time",
    segment_col: str = "segment_id",
    speed_col: str = "speed",
    msg_col: str = "message_count",
    bus_col: str = "bus_count",
) -> pd.DataFrame:
    """Roll raw 10-minute Chicago readings up to (segment_id, hour_ts).

    Null speeds are preserved (not imputed with future timestamps) to prevent
    temporal leakage and reflect the observed ~16.50% hourly missingness rate.
    """
    df = raw_df.copy()
    df["hour_ts"] = pd.to_datetime(df[time_col], errors="coerce").dt.floor("h")
    df[speed_col] = pd.to_numeric(df[speed_col], errors="coerce")
    # Chicago encodes "no reading" as -1; speeds above 85 mph are sensor spikes.
    df[speed_col] = df[speed_col].where(df[speed_col].between(0, 85))
    df[msg_col] = pd.to_numeric(df[msg_col], errors="coerce")
    df[bus_col] = pd.to_numeric(df[bus_col], errors="coerce")

    grouped = (
        df.dropna(subset=["hour_ts", segment_col])
        .groupby([segment_col, "hour_ts"], as_index=False)
        .agg(
            speed_mean=(speed_col, "mean"),
            speed_median=(speed_col, "median"),
            message_count_sum=(msg_col, "sum"),
            bus_count_sum=(bus_col, "sum"),
            n_valid_10m=(speed_col, "count"),
        )
    )
    return grouped.sort_values([segment_col, "hour_ts"]).reset_index(drop=True)
