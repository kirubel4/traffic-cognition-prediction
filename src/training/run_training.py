"""Train from a stage-3 prepared feature table; never score the test split."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pyarrow.parquet as pq

from src.features.build_features import FEATURES_35
from src.features.labeling import DEFAULT_TEST_START, DEFAULT_VAL_START, map_5state_to_3state
from src.training.train_lgbm_v3 import train_native3
from src.utils.config import load_yaml


def run_training(data_path: Path, config_path: Path, output_dir: Path) -> dict:
    """Write a new model and training-only run record in a fresh directory."""
    cfg = load_yaml(config_path)
    settings = cfg.get("training")
    if (not isinstance(settings, dict)
            or not isinstance(settings.get("params"), dict)
            or "early_stopping_rounds" not in settings):
        raise ValueError("Config requires training.params and training.early_stopping_rounds.")
    expected = FEATURES_35 + ["y", "split", "hour_ts"]
    missing = sorted(set(expected) - set(pq.read_schema(data_path).names))
    if missing:
        raise ValueError(
            f"Stage-3 prepared feature table is missing {missing}. "
            "Request the complete 35-feature handoff from Member 2; "
            "the base chicago_hourly_features.parquet is not sufficient."
        )
    # Filtering at the Parquet boundary keeps holdout targets out of training.
    frame = pd.read_parquet(data_path, columns=expected, filters=[("split", "in", [0, 1])])
    times = pd.to_datetime(frame["hour_ts"], errors="coerce")
    train_mask, val_mask = frame["split"].eq(0), frame["split"].eq(1)
    if not train_mask.any() or not val_mask.any() or times.isna().any():
        raise ValueError("Nonempty train/validation splits and valid hour_ts are required.")
    val_start, test_start = pd.Timestamp(DEFAULT_VAL_START), pd.Timestamp(DEFAULT_TEST_START)
    if not (times[train_mask] < val_start).all() or not (
        (times[val_mask] >= val_start) & (times[val_mask] < test_start)
    ).all():
        raise ValueError("Split flags must match the documented chronological date boundaries.")
    if frame.duplicated(["seg_code", "hour_ts"]).any():
        raise ValueError("Duplicate segment/hour rows in training input.")
    frame = frame.sort_values(["hour_ts", "seg_code"])
    train, val = frame[frame["split"].eq(0)], frame[frame["split"].eq(1)]
    y_train = map_5state_to_3state(train["y"])
    y_val = map_5state_to_3state(val["y"])
    # Run IDs are directory names chosen by the caller, not the historical run ID.
    output_dir.mkdir(parents=True, exist_ok=False)
    _, info = train_native3(
        train[FEATURES_35], y_train, val[FEATURES_35], y_val,
        params=settings["params"],
        early_stopping_rounds=settings["early_stopping_rounds"],
        save_path=output_dir / "model.joblib",
    )
    digest = hashlib.sha256()
    with data_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum = digest.hexdigest()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[2], check=False,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[2], check=False,
    )
    info.update({
        "run_id": output_dir.name,
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_path": str(data_path.resolve()),
        "data_sha256": checksum,
        "config": cfg["training"],
        "git_commit": revision.stdout.strip() or None,
        "working_tree_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        "python": sys.version,
        "library_versions": {name: version(name) for name in
                             ["lightgbm", "scikit-learn", "numpy", "pandas", "pyarrow"]},
        "train_rows": len(train), "validation_rows": len(val),
        "test_split_used": False,
        "validation_unknown_segments": int((~val["seg_code"].isin(train["seg_code"])).sum()),
        "class_mapping": {"0": "Open (1,2)", "1": "Busy (3)", "2": "Jammed (4,5)"},
    })
    (output_dir / "training_run.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Prepared 35-feature Parquet")
    parser.add_argument("--config", default=Path("configs/model_st.yaml"), type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory on Drive/outside Git")
    args = parser.parse_args()
    try:
        info = run_training(args.data, args.config, args.output_dir)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"Training not completed: {exc}\n")
    print(json.dumps({"run_id": info["run_id"], "best_iteration": info["best_iteration"]}))


if __name__ == "__main__":
    main()
