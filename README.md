# Traffic Congestion Prediction (DriveSafe-ML)

This team project builds and evaluates a traffic congestion prediction model as part of a teacher-assigned pilot. The team trains experiments in Google Colab using available labeled traffic data and records the work here so that contributors and reviewers can follow and reproduce it. The current Chicago dataset uses hourly road-segment congestion levels `1`–`5` (`1` = free flow, `5` = severe congestion). Chicago results should not be assumed to represent the pilot area without validation.

The repository will keep the code and notebooks used for data ingestion, preprocessing, feature engineering, training, evaluation and inference, along with documentation and experiment results. A simple interface for testing model predictions is also planned. GitHub holds code and lightweight project records; Google Drive holds large datasets and trained model files.

> **Status:** The repository structure and initial documentation are in place. Most code, configurations and tests are currently empty placeholders; the test interface and training pipeline still need to be added. Dataset figures below were provided in the initial documentation and have not been verified against the Drive files in this repository.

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

> Share Drive folders with the team and teacher using the access settings appropriate for the data. Record artifact versions and links in the storage guide.

## Repository Structure

The directories below show the intended purpose of the scaffold. Entries marked as notebooks or metadata in earlier documentation are not yet present in this checkout.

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
│   └── progress/                    # Progress records organized by ML stage
│      
├── evaluation/
│   ├── metrics.py                   # MAE, QWK, Macro F1, off-by-one accuracy
│   ├── slices.py                    # Rush-hour, weekend, and segment slices
│   └── reports/                     # Small JSON/Markdown evaluation reports
├── interface/                        # Planned model testing interface
├── models/
│   ├── __init__.py
│   └── registries/                  # Metadata JSON pointers to Drive .joblib files
├── notebooks/                       # Colab notebooks to be added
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

## Working in Google Colab

The training notebooks and runnable pipeline have not yet been added to this repository. When they are available, add setup and execution instructions here, including the Drive mount, dependency versions, inputs and output locations. Use a fresh Colab session for memory-intensive training and prefer Parquet over large CSV files where practical.

## Progress and next steps

- Record each contribution, decision, issue and outcome in [the stage-by-stage progress records](docs/progress/README.md).
- Add the actual ingestion, preprocessing, feature, training and evaluation code and cleared notebooks to Git.
- Verify the documented Drive artifacts and dataset statistics, and record versions and links in [the storage guide](docs/storage_sync.md).
- Record reproducible runs and metrics in [the experiment log](docs/experiment_log.md) as experiments are completed.
- Build an inference path and a simple interface for testing predictions.

The existing [architecture document](docs/architecture.md) describes an earlier ML-only scope; the planned test interface above is also part of the project.

## Rules to Remember

* Never commit `.parquet`, `.csv`, `.csv.gz`, `.h5`, `.joblib`, `.pkl`, `.pt`, or `.onnx` files.
* Always clear heavy notebook outputs before pushing `.ipynb` files.
* Never pool metrics from different cities/datasets (e.g., Chicago, METR-LA, Sheger, simulated Addis) into a single score.
* Avoid data leakage: split chronologically and fit preprocessing statistics using training data only. Document Colab memory limits and dependencies for each run.