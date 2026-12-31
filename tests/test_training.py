"""Training boundary and real small-model checks; no Drive data required."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.build_features import FEATURES_35
from src.training.run_training import run_training
from src.training.train_lgbm_v3 import DEFAULT_LGBM_PARAMS, train_native3


def sample():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(150, len(FEATURES_35))), columns=FEATURES_35)
    X["seg_code"] = np.tile([0, 1, 2], 50)
    X.loc[0, "lag_1h"] = np.nan  # Missing lag values are valid LightGBM inputs.
    y = pd.Series(np.tile([0, 1, 2], 50))
    return X, y


def test_defaults_match_champion_notebook():
    import json
    import ast
    notebook = json.loads(Path('notebooks/03d_chicago_lgbm_v3_max_forecast_3state_metrics.ipynb').read_text())
    code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    tree = ast.parse(code)
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == 'LGBMClassifier')
    actual = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    assert all(DEFAULT_LGBM_PARAMS[k] == v for k, v in actual.items())
    cfg = yaml.safe_load(Path('configs/model_st.yaml').read_text())
    assert cfg['training']['params'] == DEFAULT_LGBM_PARAMS


def test_real_training_roundtrip_and_category_alignment(tmp_path):
    X, y = sample()
    val = X.iloc[:30].copy()
    val['seg_code'] = pd.Categorical(val['seg_code'], categories=[2, 1, 0])
    path = tmp_path / 'model.joblib'
    model, info = train_native3(X, y, val, y.iloc[:30],
        params={'n_estimators': 8, 'min_child_samples': 2, 'n_jobs': 1}, save_path=path)
    assert info['best_iteration'] > 0
    assert model.booster_.pandas_categorical == [[0, 1, 2]]
    assert joblib.load(path).n_features_in_ == 35
    prediction_input = X.iloc[:5].copy()
    prediction_input['seg_code'] = pd.Categorical(prediction_input['seg_code'], categories=[0, 1, 2])
    assert model.predict_proba(prediction_input).shape == (5, 3)
    with pytest.raises(FileExistsError):
        train_native3(X, y, val, y.iloc[:30], save_path=path)


@pytest.mark.parametrize('problem', ['label', 'missing', 'inf', 'empty', 'length'])
def test_invalid_training_input_rejected(problem):
    X, y = sample()
    if problem == 'label': y.iloc[0] = 5
    if problem == 'missing': X = X.drop(columns='lag_1h')
    if problem == 'inf': X.loc[0, 'lag_1h'] = np.inf
    if problem == 'empty': X, y = X.iloc[:0], y.iloc[:0]
    if problem == 'length': y = y.iloc[:-1]
    with pytest.raises(ValueError): train_native3(X, y, X, y)


def test_cli_run_excludes_poisoned_holdout_and_refuses_overwrite(tmp_path):
    X, _ = sample()
    frame = X.copy()
    frame['y'] = np.tile([1, 3, 5], 50)
    frame['split'] = [0] * 90 + [1] * 30 + [2] * 30
    frame['hour_ts'] = list(pd.date_range('2023-07-01', periods=90, freq='h')) + list(
        pd.date_range('2023-08-05', periods=30, freq='h')) + list(
        pd.date_range('2023-08-19', periods=30, freq='h'))
    frame.loc[frame['split'].eq(2), 'y'] = 999  # Must never reach target mapping/fit.
    data = tmp_path / 'features.parquet'
    frame.to_parquet(data)
    cfg = {'training': {'params': {'n_estimators': 8, 'min_child_samples': 2, 'n_jobs': 1},
                        'early_stopping_rounds': 3}}
    config = tmp_path / 'training.yaml'
    config.write_text(yaml.safe_dump(cfg))
    out = tmp_path / 'run-1'
    info = run_training(data, config, out)
    assert (out / 'training_run.json').is_file()
    assert info['train_rows'] == 90 and info['validation_rows'] == 30
    assert info['test_split_used'] is False
    assert len(info['data_sha256']) == 64
    with pytest.raises(FileExistsError): run_training(data, config, out)
    frame.loc[0, 'hour_ts'] = pd.Timestamp('2023-08-20')
    frame.to_parquet(data)
    with pytest.raises(ValueError, match='chronological'): run_training(data, config, tmp_path / 'bad')


def test_incomplete_stage3_handoff_is_actionable(tmp_path):
    data = tmp_path / 'base.parquet'
    pd.DataFrame({'split': [0]}).to_parquet(data)
    with pytest.raises(ValueError, match='Member 2'):
        run_training(data, Path('configs/model_st.yaml'), tmp_path / 'run')
