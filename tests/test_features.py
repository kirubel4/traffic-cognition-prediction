"""Feature contract tests grounded in configs/features.yaml."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
FEATURES_CFG = ROOT / "configs" / "features.yaml"


def _load_features_cfg() -> dict:
    with FEATURES_CFG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_exact_35_unique_forecast_features() -> None:
    cfg = _load_features_cfg()
    feats = cfg["forecast_features_v3"]
    assert len(feats) == 35
    assert len(set(feats)) == 35


def test_native_3state_train_counts_match_5state_totals() -> None:
    cfg = _load_features_cfg()
    c5 = cfg["labels"]["five_state_counts"]["train"]
    c3 = cfg["labels"]["native_3state_train_counts"]
    assert c3[0] == c5[1] + c5[2]
    assert c3[1] == c5[3]
    assert c3[2] == c5[4] + c5[5]


def test_split_row_counts_sum_to_total() -> None:
    cfg = _load_features_cfg()
    splits = cfg["temporal_splits"]
    total = splits["train_rows"] + splits["val_rows"] + splits["test_rows"]
    assert total == cfg["dataset_summary"]["rows_saved"]
