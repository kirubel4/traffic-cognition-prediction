# System Architecture (ML-Only Scope)

This repository covers the end-to-end machine learning pipeline for hourly road-segment traffic congestion prediction (levels `1`–`5`, where `1` = free flow and `5` = severe congestion). UI and frontend components are intentionally out of scope for the current version.

## Split-Storage Design
- **GitHub (`kirubel4/traffic-cognition-prediction`):** Source code (`src/`, `evaluation/`, `tests/`), YAML configs (`configs/`), documentation (`docs/`), lightweight metadata (`data/processed/chicago_feature_meta.json`), notebooks (with heavy outputs cleared), and small reports/figures.
- **Google Drive (`DriveSafe-ML/`):** Raw shards (`data/raw/`), multi-million-row Parquet/CSV files (`data/processed/`), and trained model binaries (`model/*.joblib`).

## Pipeline Flow
1. **Ingestion (`src/ingestion/`):** Pull raw 10-minute telemetry from Chicago `sxs8-h27x` into 525 Parquet shards (`26,231,538` rows).
2. **Preprocessing (`src/preprocessing/`):** Exclude `-1` speed sentinels, aggregate to hourly buckets (`4,584,813` rows), downcast dtypes (`int16`/`int8`/`float32`), and reindex onto a complete hourly grid per segment.
3. **Features & Labeling (`src/features/`):** Split chronologically *before* fitting statistics, compute per-segment `p85` free-flow speed on `train` only, assign ordinal `1`–`5` labels, and generate past-only calendar-hour lags and rolling means (`3,828,394` labeled rows).
4. **Training (`src/training/`):** Fit histogram-based GBDT models on compact NumPy arrays within free-tier Colab RAM (~12–13 GiB), saving checkpoints to Drive `model/`.
5. **Evaluation (`evaluation/`, `src/evaluation/`):** Score `val` and `test` chronologically using MAE, QWK, Macro F1, off-by-one accuracy, and minority-class (`4`–`5`) recall.
6. **Inference & Packaging (`src/inference/`, `models/registries/`):** Bundle the selected model, feature list, `seg_to_code` lookup, and `sklearn_version` with a reproducible prediction contract (`segment_id`, `hour_ts`, lags → congestion level `1`–`5`).
