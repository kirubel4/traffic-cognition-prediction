# Traffic Congestion Prediction (DriveSafe-ML)

End-to-end machine learning pipeline for hourly road-segment traffic congestion prediction (levels `1`–`5`, where `1` = free flow and `5` = severe congestion). Built to run within **free-tier Google Colab** (\~12–13 GiB RAM) using **split storage**: GitHub versions code, configs, tests, docs, and lightweight metadata, while Google Drive stores heavy datasets and trained model weights.

> **Current Scope:** ML-only. UI, API, and frontend dashboard components are intentionally out of scope for this version.

## Links & Storage

* **GitHub Repository:** https://github.com/kirubel4/traffic-cognition-prediction
* **Shared Google Drive (`DriveSafe-ML/`):** https://drive.google.com/drive/folders/1kPu5OHPhIU8fibMvNMJup8NLCIddzqDr
  * **Raw data (`data/raw/`):** https://drive.google.com/drive/folders/1T9QqT3-Ktejes_obauh8ePmsdX4vr4zE
  * **Processed data (`data/processed/`):** https://drive.google.com/drive/folders/15FBj0B0L3fUafjCvM0CqqTxM3pgB9wZj
  * **Evaluation data (`data/evaluation/`):** https://drive.google.com/drive/folders/1rcXzGfDVU3blsJ5rfDxRWnD82qyTGpym
  * **Colab notebooks (`notebooks/`):** https://drive.google.com/drive/folders/1zcwLyVmTSVSYCbo0lbEuCjUuzslmlvjk
  * **Saved models (`model/`):** https://drive.google.com/drive/folders/1NRAhBt1wIC2sojOr4Zt0dwoXAAH_NCaZ
  * **Evaluation results (`result/`):** https://drive.google.com/drive/folders/1w9eceMNq93jWi1KYe5pmZonuBhe1exdM
* **Primary Dataset Source:** [Chicago Traffic Tracker – Historical Congestion Estimates by Segment (sxs8-h27x)](https://www.google.com/search?q=https%3A%2F%2Fdata.cityofchicago.org%2FTransportation%2FChicago-Traffic-Tracker-Historical-Congestion-Esti%2Fsxs8-h27x)

> Before sharing this repository publicly, make sure `DriveSafe-ML/` in Google Drive is set to **Anyone with the link → Viewer** so collaborators can open the linked folders without hitting access prompts.

## Repository Structure

```text
traffic-cognition-prediction/
├── .github/workflows/
│   └── ci.yml                       # Lint, unit tests, and leakage checks
├── configs/
│   ├── data.yaml                    # Dataset sources, date windows, split rules
│   ├── features.yaml                # Lag windows, rolling stats, free-flow rules
│   ├── model_baseline.yaml          # Baseline / GBDT hyperparameters
│   └── model_st.yaml                # Spatio-temporal model config (future)
├── data/
│   ├── raw/                         # .gitkeep (525 raw Parquet shards stay in Drive)
│   ├── processed/                   # chicago_feature_meta.json (.parquet/.csv stay in Drive)
│   ├── external/                    # Small static references if added later
│   └── evaluation/                  # Frozen evaluation manifests / metadata
├── docs/
│   ├── architecture.md              # Split-storage & ML pipeline architecture
│   ├── data_dictionary.md           # Column schemas, dtypes, splits, class balance
│   ├── experiment_log.md            # Per-run metrics table (MAE, QWK, Macro F1)
│   ├── storage_sync.md              # Drive manifest & naming conventions
│   └── team/                        # 5-member ML lifecycle ownership docs
│      
├── evaluation/
│   ├── metrics.py                   # MAE, QWK, Macro F1, off-by-one accuracy
│   ├── slices.py                    # Rush-hour, weekend, and segment slices
│   └── reports/                     # Small JSON/Markdown evaluation reports
├── models/
│   ├── __init__.py
│   └── registries/                  # Metadata JSON pointers to Drive .joblib files
├── notebooks/
│   ├── 01_chicago_download_and_aggregate_hourly.ipynb
│   └── 02_chicago_clean_and_prepare.ipynb
├── results/
│   └── figures/                     # Compact evaluation plots (PNG)
├── src/
│   ├── ingestion/                   # API downloaders & shard writers
│   ├── preprocessing/               # Sentinel cleaning, hourly rollup, downcasting
│   ├── features/                    # Hourly grid reindex, calendar-hour lags, labeling
│   ├── training/                    # Free-tier-safe training scripts
│   ├── evaluation/                  # Backtesting & calibration helpers
│   ├── inference/                   # Model bundle loader & prediction contract
│   └── utils/                       # Logging, seeding, path helpers
├── tests/
│   ├── test_features.py             # Schema, dtype, and NaN/inf checks
│   ├── test_leakage.py              # Chronological split & train-only p85 assertions
│   └── test_inference.py            # Prediction contract smoke tests
├── .env.example
├── .gitignore
├── AGENTS.md
├── pyproject.toml
└── README.md
```

*(Drive uses singular `model/` and `result/`; this Git repo uses plural `models/` and `results/`.)*

## Current Dataset Summary (`sxs8-h27x`, 6-Month Slice)

* **Raw shards (`chicago_sxs8_6m_parts/`):** 525 Parquet parts, `26,231,538` 10-minute rows (`2023-03-08 00:00:00` → `2023-09-08 12:00:00`), `1,047` unique road segments, `0` corrupt files.
* **Hourly aggregation (`chicago_sxs8_6m_hourly.parquet`):** `4,584,813` rows (`21.8 MiB`), `16.50%` null `speed_mean` (`-1` sentinels excluded).
* **Labeled feature table (`chicago_hourly_features.parquet`):** `3,828,394` rows (`56.6 MB`), `0` duplicates, `0` out-of-range speeds (`< 0` or `> 85` mph).
* **Chronological splits (no random shuffling):**
  * `train` (`0`): `3,136,640` rows (`< 2023-08-04 12:00:00`)
  * `val` (`1`): `293,851` rows (`2023-08-04 12:00:00` → `< 2023-08-18 12:00:00`)
  * `test` (`2`): `397,903` rows (`>= 2023-08-18 12:00:00`)
* **Train class distribution (`1` = free flow, `5` = severe congestion; global train p85 fallback = `30.0` mph):**
  * Level `1`: `1,664,023` (`53.1%`)
  * Level `2`: `1,236,567` (`39.4%`)
  * Level `3`: `213,320` (`6.8%`)
  * Level `4`: `18,173` (`0.58%`)
  * Level `5`: `4,557` (`0.15%`)
* **Calendar-hour lag missing rates:** `lag_1h`: `4.53%` | `lag_24h`: `3.57%` | `lag_168h`: `5.74%`

See `docs/data_dictionary.md` for full column definitions and `docs/storage_sync.md` for exact Drive artifact sizes.

## Team Workflow (5-Member ML Division)

| Member | Stage Owned | Primary Folders | Handoff |
| :--- | :--- | :--- | :--- |
| **Member 1** | Dataset Collection & Cleaning | `notebooks/01_*`, `src/ingestion/`, `src/preprocessing/`, `configs/data.yaml`, `docs/data_dictionary.md` | Clean `chicago_sxs8_6m_hourly.parquet` in Drive |
| **Member 2** | Feature Engineering, Labeling & Splits | `notebooks/02_*`, `src/features/`, `configs/features.yaml`, `data/processed/chicago_feature_meta.json`, `tests/test_leakage.py`, `tests/test_features.py` | Leak-free `chicago_hourly_features.parquet` + passing tests |
| **Member 3** | Model Selection & Training | `notebooks/03_*`, `src/training/`, `configs/model_baseline.yaml`, `configs/model_st.yaml` | Trained `.joblib` checkpoints in Drive `model/` |
| **Member 4** | Evaluation, Calibration & Error Analysis | `evaluation/`, `src/evaluation/`, `results/figures/`, `docs/experiment_log.md` | Metrics reports (MAE, QWK, Macro F1, class `4–5` recall) |
| **Member 5** | Model Packaging & Deployment Prep | `src/inference/`, `models/registries/`, `tests/test_inference.py`, `.github/workflows/ci.yml`, `pyproject.toml` | Self-contained inference bundle + metadata JSON |

## Quick Start (Free-Tier Google Colab)

1. Add a shortcut to `DriveSafe-ML` in your `My Drive` so it mounts at `/content/drive/MyDrive/DriveSafe-ML`.
2. Skip `notebooks/01_chicago_download_and_aggregate_hourly.ipynb` unless you need to re-download the raw shards from `sxs8-h27x`.
3. Run `notebooks/02_chicago_clean_and_prepare.ipynb` only if you change bin thresholds, splits, or lag features (writes `chicago_hourly_features.parquet` and `chicago_feature_meta.json`).
4. Start a **fresh Colab session** for training (`notebooks/03_*`) so peak memory stays comfortably within \~12–13 GiB RAM, and always read `.parquet` instead of `.csv`.

## Status & Next Updates

* \[x\] Raw Chicago `sxs8-h27x` 6-month pull & integrity check (525 shards, 0 bad files)
* \[x\] Hourly aggregation (`4,584,813` rows)
* \[x\] Leak-free feature table with chronological splits & calendar-hour lags (`3,828,394` rows)
* \[x\] Split-storage GitHub & Google Drive layout
* \[ \] Populate `docs/` & `docs/team/` files and commit cleared notebooks
* \[ \] Train baseline vs. class-weighted models in `03_chicago_train_and_eval.ipynb`
* \[ \] Log verified metrics in `docs/experiment_log.md` and `evaluation/reports/`
* \[ \] Package final model bundle for inference handoff

## Rules to Remember

* Never commit `.parquet`, `.csv`, `.csv.gz`, `.h5`, `.joblib`, `.pkl`, `.pt`, or `.onnx` files.
* Always clear heavy notebook outputs before pushing `.ipynb` files.
* Never pool metrics from different cities/datasets (e.g., Chicago, METR-LA, Sheger, simulated Addis) into a single score.
* Follow `AGENTS.md` for leakage guards and free-tier Colab memory conventions.