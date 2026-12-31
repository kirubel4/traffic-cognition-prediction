"""Build the exact 35 past-only forecast features used by v3 Native-3.

Excludes all same-hour nowcast columns (message_count_sum, bus_count_sum,
n_valid_10m) and excludes the rejected v4 in-sample seg_hour_jam_rate feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES_35: list[str] = [
    "seg_code",
    "hour",
    "dow",
    "is_weekend",
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_24h",
    "lag_168h",
    "roll_3h_mean",
    "roll_24h_mean",
    "seg_p85_train",
    "trend_1_2",
    "trend_1_3",
    "dev_from_24h",
    "dev_from_168h",
    "dev_from_roll3h",
    "dev_from_roll24h",
    "lag_1h_ratio",
    "roll_3h_ratio",
    "lag_168h_ratio",
    "road_vs_city_lag1h",
    "lag_1h_isna",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "msg_cnt_lag1h",
    "bus_cnt_lag1h",
    "n_valid_lag1h",
    "city_lag1h_msg_sum",
    "city_lag1h_bus_sum",
    "city_lag1h_spd_mean",
    "city_lag1h_spd_std",
    "city_lag1h_slow_frac",
]


def add_cyclical_time_features(df: pd.DataFrame, time_col: str = "hour_ts") -> pd.DataFrame:
    """Add calendar and cyclical sin/cos hour and day-of-week features."""
    out = df.copy()
    ts = pd.to_datetime(out[time_col])
    out["hour"] = ts.dt.hour.astype("int8")
    out["dow"] = ts.dt.dayofweek.astype("int8")
    out["is_weekend"] = (out["dow"] >= 5).astype("int8")
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0).astype("float32")
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0).astype("float32")
    out["dow_sin"] = np.sin(2.0 * np.pi * out["dow"] / 7.0).astype("float32")
    out["dow_cos"] = np.cos(2.0 * np.pi * out["dow"] / 7.0).astype("float32")
    return out


def build_v3_past_only_features(
    hourly_df: pd.DataFrame,
    seg_to_code: dict[str, int],
    seg_p85_train: dict[str, float],
    global_p85: float = 30.0,
    segment_col: str = "segment_id",
    time_col: str = "hour_ts",
    speed_col: str = "speed_mean",
) -> pd.DataFrame:
    """Compute leak-free past-only lags, rolling stats, and city-wide lag-1h context."""
    df = hourly_df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    # Dense hourly grid per segment, so shift(k) means exactly k clock hours.
    hours = pd.date_range(df[time_col].min(), df[time_col].max(), freq="h")
    grid = pd.MultiIndex.from_product(
        [df[segment_col].unique(), hours], names=[segment_col, time_col]
    )
    df["_observed"] = True
    df = df.set_index([segment_col, time_col]).reindex(grid).reset_index()
    df = df.sort_values([segment_col, time_col])
    df = add_cyclical_time_features(df, time_col=time_col)

    seg_str = df[segment_col].astype(str)
    df["seg_code"] = seg_str.map(seg_to_code).fillna(-1).astype("int32").astype("category")
    df["seg_p85_train"] = seg_str.map(seg_p85_train).fillna(global_p85).astype("float32")

    grp = df.groupby(segment_col, observed=True)
    for k in (1, 2, 3, 24, 168):
        df[f"lag_{k}h"] = grp[speed_col].shift(k).astype("float32")

    df["msg_cnt_lag1h"] = grp["message_count_sum"].shift(1).astype("float32")
    df["bus_cnt_lag1h"] = grp["bus_count_sum"].shift(1).astype("float32")
    df["n_valid_lag1h"] = grp["n_valid_10m"].shift(1).astype("float32")

    # Rolling means strictly use past hours (shift(1) before rolling)
    df["roll_3h_mean"] = (
        grp[speed_col].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).astype("float32")
    )
    df["roll_24h_mean"] = (
        grp[speed_col].transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean()).astype("float32")
    )

    df["lag_1h_isna"] = df["lag_1h"].isna().astype("int8")
    df["trend_1_2"] = (df["lag_1h"] - df["lag_2h"]).astype("float32")
    df["trend_1_3"] = (df["lag_1h"] - df["lag_3h"]).astype("float32")
    df["dev_from_24h"] = (df["lag_1h"] - df["lag_24h"]).astype("float32")
    df["dev_from_168h"] = (df["lag_1h"] - df["lag_168h"]).astype("float32")
    df["dev_from_roll3h"] = (df["lag_1h"] - df["roll_3h_mean"]).astype("float32")
    df["dev_from_roll24h"] = (df["lag_1h"] - df["roll_24h_mean"]).astype("float32")

    denom = df["seg_p85_train"].replace(0, np.nan)
    df["lag_1h_ratio"] = (df["lag_1h"] / denom).astype("float32")
    df["roll_3h_ratio"] = (df["roll_3h_mean"] / denom).astype("float32")
    df["lag_168h_ratio"] = (df["lag_168h"] / denom).astype("float32")

    # City-wide lag-1h context aggregated across all segments at the same hour
    city = (
        df.groupby(time_col, as_index=False)
        .agg(
            city_lag1h_msg_sum=("msg_cnt_lag1h", "sum"),
            city_lag1h_bus_sum=("bus_cnt_lag1h", "sum"),
            city_lag1h_spd_mean=("lag_1h", "mean"),
            city_lag1h_spd_std=("lag_1h", "std"),
            city_lag1h_slow_frac=("lag_1h_ratio", lambda s: float((s < 0.7).mean())),
        )
    )
    df = df.merge(city, on=time_col, how="left")
    df["road_vs_city_lag1h"] = (df["lag_1h"] - df["city_lag1h_spd_mean"]).astype("float32")
    # Keep only the rows the caller passed in.
    return df[df["_observed"].notna()].drop(columns="_observed").reset_index(drop=True)
