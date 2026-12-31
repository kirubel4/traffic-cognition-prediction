"""Leakage guardrail tests for DriveSafe-ML v3 forecast feature config."""

from pathlib import Path
import pandas as pd
import yaml

from src.features.build_features import FEATURES_35, build_v3_past_only_features
from src.preprocessing.hourly_rollup import aggregate_to_hourly

ROOT = Path(__file__).resolve().parents[1]
FEATURES_CFG = ROOT / "configs" / "features.yaml"


def _load_features_cfg() -> dict:
    with FEATURES_CFG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_no_forbidden_nowcast_columns_in_forecast_features() -> None:
    cfg = _load_features_cfg()
    forecast = set(cfg["forecast_features_v3"])
    forbidden = set(cfg["forbidden_nowcast_columns"])
    overlap = forecast & forbidden
    assert not overlap, f"Nowcast/target leakage detected: {sorted(overlap)}"


def test_rejected_v4_target_encoding_absent() -> None:
    cfg = _load_features_cfg()
    forecast = set(cfg["forecast_features_v3"])
    rejected = set(cfg["rejected_features"])
    overlap = forecast & rejected
    assert not overlap, f"Rejected overfitting feature(s) present: {sorted(overlap)}"


def test_temporal_splits_strictly_ordered() -> None:
    cfg = _load_features_cfg()
    splits = cfg["temporal_splits"]
    assert splits["val_start"] < splits["test_start"]


def _hourly(hours: list[int], speeds: list[float]) -> pd.DataFrame:
    start = pd.Timestamp("2023-03-08")
    return pd.DataFrame(
        {
            "segment_id": "1",
            "hour_ts": [start + pd.Timedelta(hours=h) for h in hours],
            "speed_mean": speeds,
            "message_count_sum": 1,
            "bus_count_sum": 1,
            "n_valid_10m": 1,
        }
    )


def _build(df: pd.DataFrame) -> pd.DataFrame:
    return build_v3_past_only_features(df, {"1": 0}, {"1": 30.0})


def test_current_and_future_speeds_do_not_change_features() -> None:
    hours = list(range(30))
    base = [20.0 + h % 5 for h in hours]
    changed = base[:25] + [99.0] * 5
    a = _build(_hourly(hours, base))[FEATURES_35].iloc[:26]
    b = _build(_hourly(hours, changed))[FEATURES_35].iloc[:26]
    pd.testing.assert_frame_equal(a, b)


def test_lag_is_not_filled_across_a_time_gap() -> None:
    out = _build(_hourly([0, 5], [20.0, 25.0]))
    assert len(out) == 2
    assert pd.isna(out["lag_1h"].iloc[1])


def test_minus_one_sentinel_is_ignored() -> None:
    raw = pd.DataFrame(
        {
            "time": ["2023-03-08 00:00", "2023-03-08 00:10"],
            "segment_id": "1",
            "speed": [-1, 30],
            "message_count": 1,
            "bus_count": 1,
        }
    )
    assert aggregate_to_hourly(raw)["speed_mean"].iloc[0] == 30
