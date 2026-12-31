"""Train the DriveSafe-ML v3 Native-3 LightGBM champion model.

Uses the exact 35 past-only forecast features and early stopping (40 rounds).
Saves .joblib weights to Google Drive (never committed to Git).
"""

from __future__ import annotations

import time
import sys
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build_features import FEATURES_35
from src.utils.io import get_peak_rss_mb

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "learning_rate": 0.06,
    "num_leaves": 95,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_estimators": 700,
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
    if (cfg.get("objective") != "multiclass" or cfg.get("num_class") != 3
            or cfg.get("metric") != "multi_logloss"):
        raise ValueError("This trainer requires multiclass, num_class=3 and multi_logloss.")
    if early_stopping_rounds < 1:
        raise ValueError("early_stopping_rounds must be positive.")
    for name, X, y in [("train", X_train, y_train), ("validation", X_val, y_val)]:
        missing = sorted(set(FEATURES_35) - set(X.columns))
        if missing:
            raise ValueError(f"{name}: missing prepared features: {missing}")
        if X.empty or len(X) != len(y):
            raise ValueError(f"{name}: features and labels must have equal nonzero lengths.")
        if pd.isna(y).any() or not set(y).issubset({0, 1, 2}):
            raise ValueError(f"{name}: labels must be native classes 0, 1, 2.")
        has_inf = any(np.isinf(X[column].astype("float64")).any() for column in FEATURES_35)
        if has_inf or X["seg_code"].isna().any():
            raise ValueError(f"{name}: infinite features or missing segment codes.")
    if set(y_train) != {0, 1, 2}:
        raise ValueError("Training data must contain all three native classes.")
    if save_path is not None and Path(save_path).exists():
        raise FileExistsError(f"Refusing to overwrite model: {save_path}")

    Xt = X_train[FEATURES_35].copy()
    Xv = X_val[FEATURES_35].copy()
    categories = sorted(Xt["seg_code"].unique())
    Xt["seg_code"] = pd.Categorical(Xt["seg_code"], categories=categories)
    Xv["seg_code"] = pd.Categorical(Xv["seg_code"], categories=categories)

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

    peak_rss_mb = get_peak_rss_mb()
    if sys.platform == "darwin":
        peak_rss_mb = round(peak_rss_mb / 1024, 1)
    info: dict[str, Any] = {
        "params": cfg,
        "features": FEATURES_35,
        "early_stopping_rounds": early_stopping_rounds,
        "best_iteration": int(model.best_iteration_),
        "valid_multi_logloss": float(model.best_score_["valid_0"]["multi_logloss"]),
        "train_runtime_sec": runtime_sec,
        "peak_rss_mb": peak_rss_mb,
        "n_features": len(FEATURES_35),
    }

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out, compress=3)
        info["model_path"] = str(out)
        info["model_mb"] = round(out.stat().st_size / (1024 * 1024), 2)

    return model, info
