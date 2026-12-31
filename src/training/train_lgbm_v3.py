"""Train the DriveSafe-ML v3 Native-3 LightGBM champion model.

Uses the exact 35 past-only forecast features and early stopping (40 rounds).
Saves .joblib weights to Google Drive (never committed to Git).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import pandas as pd

from src.features.build_features import FEATURES_35
from src.utils.io import get_peak_rss_mb

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 1000,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def train_native3(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 40,
    save_path: str | Path | None = None,
) -> tuple[lgb.LGBMClassifier, dict[str, Any]]:
    """Fit LightGBM v3 Native-3 classifier and optionally persist via joblib."""
    cfg = dict(DEFAULT_LGBM_PARAMS)
    if params:
        cfg.update(params)

    Xt = X_train[FEATURES_35].copy()
    Xv = X_val[FEATURES_35].copy()
    Xt["seg_code"] = Xt["seg_code"].astype("category")
    Xv["seg_code"] = Xv["seg_code"].astype("category")

    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(**cfg)
    model.fit(
        Xt,
        y_train,
        eval_set=[(Xv, y_val)],
        categorical_feature=["seg_code"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    runtime_sec = round(time.perf_counter() - t0, 2)

    info: dict[str, Any] = {
        "best_iteration": int(model.best_iteration_),
        "valid_multi_logloss": float(model.best_score_["valid_0"]["multi_logloss"]),
        "train_runtime_sec": runtime_sec,
        "peak_rss_mb": get_peak_rss_mb(),
        "n_features": len(FEATURES_35),
    }

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out)
        info["model_path"] = str(out)
        info["model_mb"] = round(out.stat().st_size / (1024 * 1024), 2)

    return model, info
