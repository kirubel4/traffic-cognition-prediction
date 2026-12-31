# Stage 4 training runbook and upstream handoffs

## Scope and status

This addition makes the training module runnable and checks its boundary with stage 3. Historical Colab notebooks and reported results remain historical evidence; a new run must use a new ID. This work does not rerun the full Chicago dataset, verify Drive permissions, generate test metrics, package an inference bundle or build an interface.

The native-3 notebook is the reference for model parameters: 700 maximum estimators, learning rate 0.06, 95 leaves, 60 minimum child samples, subsample 0.8 with frequency 1, column sampling 0.8, seed 42 and early stopping patience 40. `configs/model_st.yaml` now has a separate `training` section for these settings; its existing results and operating modes are historical records, not training inputs or pass/fail criteria.

## Two supported entry paths

1. To follow the original experiment, open `notebooks/03d_chicago_lgbm_v3_max_forecast_3state_metrics.ipynb` in Colab, mount the shared Drive, inspect its paths and change its hardcoded `RUN_ID` before running. The notebook builds additional features from the base feature table. It also contains evaluation cells: leave those to Member 4 if performing training only.
2. To use the reusable command below, obtain a prepared 35-feature table from Member 2. It must already contain the exact columns and semantics used by the champion notebook. The command deliberately does not rebuild features or silently substitute a different formula. The currently documented base `chicago_hourly_features.parquet` does not contain all 35 prepared features.

From the repository root in a Python 3.11 or 3.12 environment (Colab/Linux recommended for the pinned packages):

```bash
python -m pip install -e '.[training,dev]'
python -m src.training.run_training --help
python -m pytest tests/test_training.py
python -m src.training.run_training \
  --data /content/drive/MyDrive/DriveSafe-ML/data/processed/PREPARED_35_FEATURES.parquet \
  --config configs/model_st.yaml \
  --output-dir /content/drive/MyDrive/DriveSafe-ML/model/NEW_UNIQUE_RUN_ID
```

`PREPARED_35_FEATURES.parquet` and `NEW_UNIQUE_RUN_ID` are placeholders, not claims that these artifacts exist. The optional `training` dependencies select the documented LightGBM, sklearn and pandas versions with a NumPy range compatible with this environment. They do not establish the exact historical environment (the supplied docs report NumPy 2.4.6 without a lockfile). Every new command run records actual installed versions. The separate `training-experiments` extra provides the documented XGBoost version for the rejected v4 experiment, which is not part of the champion path.

## Training input contract

- All 35 numeric feature columns in `src/features/build_features.py::FEATURES_35`; additional columns are not selected for fitting.
- `y`: original labels 1–5. Training maps these to 0=Open, 1=Busy, 2=Jammed using the existing stage-3 mapping.
- `split`: 0=train, 1=validation, 2=test. Only 0/1 are loaded by the training command.
- `hour_ts`: valid timestamps using the documented dataset convention. Train dates precede `2023-08-04 12:00`; validation dates run from that boundary to before `2023-08-18 12:00`.
- Unique `(seg_code, hour_ts)` rows; nonempty train/validation sets; all three native classes in training. Missing lag values are allowed, infinity and missing segment codes are rejected. Validation categories use the training mapping; unseen segments become missing categories and their row count is recorded.

Feature provenance and train-only fitting of upstream statistics must be confirmed by Member 2. Column names and chronological flags alone cannot prove that a feature was computed without leakage.

## Outputs and evidence

Each new output directory holds:

- `model.joblib`: the fitted model, compressed like the reference notebook; never commit model weights to Git.
- `training_run.json`: actual parameters, feature order, class mapping, early stopping, best iteration, validation loss, row counts, runtime, peak process RSS, library/Python versions, input SHA-256, source path, Git revision and dirty-tree status. Process RSS includes earlier work in the same process; it is not an incremental model-only memory measurement.

The command refuses existing output directories. Failed runs can leave an incomplete directory; inspect the failure and use a new run ID. It writes no test predictions or test metrics, and does not overwrite the historical registry, experiment log or claimed champion score. Share the new run record with Member 4; inference packaging remains a later-stage task.

## Earlier-stage handoffs — report to the team

These are assignments for review, not changes made to earlier-stage files or messages sent externally.

| Owner | Observed gap | Requested completion / evidence |
| --- | --- | --- |
| Member 1 — collection and cleaning | `src/ingestion/download_chicago.py::fetch_window` returns one limited API response; the stage-1 docs describe full pagination, retries and 525 shards. `requests` is also absent from the package dependencies. | Confirm the collection notebook reproduces the documented download, identify the supported entry point, document pagination/completeness and declare its dependency. |
| Member 1 — preprocessing | The reusable rollup takes one DataFrame. The collection notebook does correctly combine shard-level speed sums and valid counts before taking means, but that orchestration is not exposed by the module. | Document the supported notebook execution order (including resume cells), preserve its sum/count aggregation when promoting it to modules, and provide the output uniqueness audit and version/checksum. |
| Member 2 — features and labeling | The current feature builder uses `lag_1h_ratio < 0.7` for city slow fraction; the champion notebook uses `lag_1h < 20 mph`. City context is also built over different row populations (dense grid versus the retained labeled table). | Reconcile definitions against the champion notebook, export the approved prepared 35-feature table, and test notebook/module parity including gaps and city aggregates. Stage 4 will not choose the formula for stage 3. |
| Member 2 — feature handoff | The storage guide says `chicago_feature_meta.json` is in Git, but it is absent here; the base feature schema is insufficient for the new prepared-feature command. | Supply metadata and exact prepared-feature artifact location/version/checksum, segmentation/category mapping, train-only p85 values/fallback and split boundaries. Confirm the separate p85 used for targets versus model features. |
| Members 1 and 2 | Drive paths and dataset counts are documented but have not been checked in this local session. | Confirm team access and artifact identity. Keep large data in Drive; record lightweight manifests and evidence in the owned stages. |

## Verification for this addition

`tests/test_training.py` covers a real small-model save/load, notebook/config parameter parity, category consistency, invalid inputs, immutable run directories, missing stage-3 columns, split-date validation and a poisoned test target that must never reach training. Passing synthetic checks does not reproduce the reported 325-tree champion or certify the full input dataset.

### Local verification on 2026-12-31

- Passed: AST parsing of changed Python files; TOML/YAML parsing; exact trainer/config/champion-notebook parameter comparison; Git whitespace checks.
- Runtime suite pending: attempted `python -m pytest tests/test_training.py` in an isolated Python 3.11 environment, but pytest and model libraries could not be installed because package downloads repeatedly timed out. No real-model test or full Chicago training run is claimed as passed.
- Next validation for Member 3: install `.[training,dev]` in Colab/Linux, run `tests/test_training.py`, then run a new training ID only after Member 2 supplies the approved feature artifact. Record actual results here.
