# Training Doc 4: Rejected `v4` Ensemble & All Training Failures / Fixes

Honest engineering requires documenting **what failed** so teammates do not waste hours repeating dead ends.

## Rejected Experiment: `v4` LightGBM + XGBoost Ensemble (`40` Features)

- **Notebook:** [03f_chicago_native3_v4_ensemble.ipynb](https://colab.research.google.com/drive/1RjNQLRXCMsFhegPxwRCEzb9w-qOy8qfo?ouid=101528737074897030283)
- **Hypothesis:** Adding 5 new features (including `seg_hour_jam_rate` target encoding) and blending LightGBM `4.6.0` with XGBoost `3.4.1` would push jam detection past `65/100` without losing precision.
- **What actually happened:**
  - **LightGBM `v4`:** Stopped early at only **`76` trees** (`1.67 MB`), `valid log_loss = 0.243217` (worse than `v3 Native-3`'s `0.239896`).
  - **XGBoost `v4`:** Stopped around `100` trees (`3.40 MB`), `valid log_loss = 0.244721`, runtime `555.1s`.
  - **Best VAL blend (`0.85 LGB + 0.15 XGB`):** `valid log_loss = 0.243150` — still strictly **worse** than single `v3 Native-3`.
  - **Unseen test Alert comparison:** `v4` `[1.0, 3.0, 70.0]` dropped to **`85.7/100` exact**, **`56.9/100` jams caught**, and **`7.8/100` false jams** (losing on every metric to `v3 Native-3` Alert: `88.0/100`, `60.6/100`, `5.8/100`).
- **Root cause:** `seg_hour_jam_rate` was computed in-sample on training data, causing LightGBM and XGBoost to over-rely on memorized segment-hour rates and overfit early instead of learning generalizable traffic dynamics.
- **Decision:** **Reject `v4` completely** and retain `v3 Native-3` as the sole final champion.
- **Secondary warning observed:** `sklearn` printed `UserWarning: The y_pred values do not sum to one` during blend multiplier grid search due to floating-point rounding after unnormalized class weighting; harmless during `argmax` search, but noted for future clean renormalization.

## Complete Log of Training Errors & Fixes Across Phases

| Error / Problem | Root Cause | Correction Applied |
| :--- | :--- | :--- |
| **`HistGradientBoostingClassifier` failed (`cardinality 1045 > max_bins 255`)** | Scikit-learn HGB caps native categorical features at 255 distinct categories; Chicago has 1,047 segments. | Passed `categorical_features=None` to finish baseline comparison, then upgraded permanently to LightGBM native `category`. |
| **`NameError: name 'FEATURE_COLS' is not defined`** | Colab runtime disconnected and restarted mid-workflow, clearing in-memory variables. | Replaced implicit notebook globals with explicit column lists saved in `configs/features.yaml` and `src/features/build_features.py`. |
| **Duplicate `03d` notebook in Drive** | Saving an updated 3-state notebook created two files with the same title (`19.0 KB` older vs. `24.3 KB` newer). | Documented exact direct link to the newer `24.3 KB` copy for Git push; flagged older copy for housekeeping cleanup. |
| **Memory caution on 3.1M-row CPU training** | Free-tier Colab provides ~12–13 GiB RAM total. | Logged `avail_mb` and `peak_rss_mb` before/after prep and fit (`2,608.7 MB` peak RSS for `v3 Native-3`), leaving safe headroom. |
