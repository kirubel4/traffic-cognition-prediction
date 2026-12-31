# Stage 4: Model Training

## 2026-12-25 → 2026-12-30 — Full Training Progression to `v3 Native-3` Champion

- **Date and contributor:** 2026-12-25 through 2026-12-30; Member 3 role (Model Selection & Training) executed in Google Colab with **Ergabus Hirpha**.
- **Goal:** Iteratively design, train, and select the strongest, most compact, leak-free traffic congestion forecasting model that fits comfortably inside free-tier Google Colab CPU and RAM limits (~12–13 GiB) while maximizing real jam detection.
- **Work completed:**
  - Built simple baselines first (Persistence rule + `HistGradientBoostingClassifier` on `fast60d`) — documented in [`01_baselines_and_nowcast_vs_forecast.md`](01_baselines_and_nowcast_vs_forecast.md).
  - Scaled up to LightGBM `v2` (`26` features, regressor + classifier) and `v3 Max Forecast` 5-class (`35` past-only features) — documented in [`02_v2_and_v3_five_state_iterations.md`](02_v2_and_v3_five_state_iterations.md).
  - Retrained **`v3 Native-3`** (`num_class=3`, `35` past-only features, early stopping `40` rounds) directly on `Open / Busy / Jammed` — documented in [`03_v3_native3_champion_decision.md`](03_v3_native3_champion_decision.md).
  - Attempted an experimental **`v4` LightGBM + XGBoost (`3.4.1`) ensemble** (`40` features with in-sample `seg_hour_jam_rate`), documented its overfitting failure, and logged every training error & fix in [`04_rejected_v4_ensemble_and_training_failures.md`](04_rejected_v4_ensemble_and_training_failures.md).
- **Results (Selected Champion: `v3 Native-3`):**
  - **Dataset version:** `chicago_hourly_features.parquet` (`3,828,394` rows; `train`: `3,136,640`, `val`: `293,851`, `test`: `397,903`).
  - **Reported Colab dependency versions (not independently verified):** `lightgbm==4.6.0`, `scikit-learn==1.6.1`, `numpy==2.4.6`, `pandas==2.2.3`.
  - **Best iteration:** **`325`** (early stopped with patience `40`).
  - **Validation log-loss:** **`0.239896`** (beat `v4` LightGBM `0.243217`, XGBoost `0.244721`, and blend `0.243150`).
  - **Runtime & memory:** **`933.3s`** (~15.5 min) on Colab CPU; peak RSS **`2,608.7 MB`**.
  - **Saved weights (Drive only):** `DriveSafe-ML/model/20261230_chicago_lgbm_v3_native3_forecast.joblib` (**`6.28 MB`**).
- **Links:**
  - Deep-dive docs:
    - [`01_baselines_and_nowcast_vs_forecast.md`](01_baselines_and_nowcast_vs_forecast.md)
    - [`02_v2_and_v3_five_state_iterations.md`](02_v2_and_v3_five_state_iterations.md)
    - [`03_v3_native3_champion_decision.md`](03_v3_native3_champion_decision.md)
    - [`04_rejected_v4_ensemble_and_training_failures.md`](04_rejected_v4_ensemble_and_training_failures.md)
  - Colab notebooks: [03_chicago_train_and_eval.ipynb](https://colab.research.google.com/drive/1B9d3DBGTnS7uOPG_B2uvQ8WEGNfMQY_r?ouid=101528737074897030283) | [03c_v2_forecast_upgrade.ipynb](https://colab.research.google.com/drive/10C_iqrgQMmA50n4eAT74gcM902eO_xK_?ouid=101528737074897030283) | [03d_v3_max_forecast.ipynb](https://colab.research.google.com/drive/1E1yx891AHOWyP_glwLh_CgZc1Sw922ld?ouid=101528737074897030283) | [03d_3state (use newer 24.3 KB copy)](https://colab.research.google.com/drive/10iWS_bTnmjOUcKFs6QoyyNLWjfaGGmAM?ouid=101528737074897030283) | [03f_v4_ensemble.ipynb (rejected)](https://colab.research.google.com/drive/1RjNQLRXCMsFhegPxwRCEzb9w-qOy8qfo?ouid=101528737074897030283)
  - Metric JSONs (Drive): [v3 Native-3](https://drive.google.com/file/d/13-wxWojHNJlNM3KQDY-tkceZij-HYYyo/view?usp=drivesdk) | [v3 wrapped 3-state](https://drive.google.com/file/d/1-wSf_WAQs91xMHWk0yRfGBliZYH7USUy/view?usp=drivesdk) | [v3 5-state](https://drive.google.com/file/d/1DTxcJ-_AupZ14YrZoz5hMdMIZnYEP_we/view?usp=drivesdk)
  - Repo files (ready to push): `configs/model_baseline.yaml`, `configs/model_st.yaml`, `src/training/train_lgbm_v3.py`
  - Upstream: [Stage 3](../03-feature-engineering/README.md) | Downstream: [Stage 5](../05-evaluation/README.md)
- **Next steps:**
  - Stage 4 configs, trainer, notebooks and supporting records were imported and pushed; see the training runbook for the remaining reproducibility boundary.
  - Optionally archive/delete the older `19.0 KB` duplicate `03d` notebook in Drive.

## 2026-12-31 — Training entry point and reproducibility checks

- **Work:** Aligned trainer defaults with the native-3 notebook, aligned train/validation category encodings, added input validation, a prepared-feature training command and immutable run output records. Added training dependencies and focused tests.
- **Details and upstream assignments:** [Training runbook and handoffs](05_training_runbook_and_handoffs.md).
- **Limit:** No full Chicago rerun or Drive artifact verification has been performed. Earlier-stage implementation, evaluation, inference and interface files were not changed by this addition.
- **Local checks:** Syntax, config/notebook parameter parity and whitespace checks passed. Runtime tests remain pending because dependency downloads timed out; see the runbook for the exact validation command.
