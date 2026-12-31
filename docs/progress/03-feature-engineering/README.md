# 03 — Feature Engineering, Labeling & Splits (Phases 3, 8, 9, 10 & v4 Audit)

**Owner:** Member 2 (Feature Engineering, Labeling & Splits)  
**Source Notebooks:** [`02_chicago_clean_and_prepare.ipynb`](https://colab.research.google.com/drive/1hXgvEn-OI6ZGI1HW2T8BPYa-iit_Qh1z?ouid=101528737074897030283), `03b_*`, `03c_*`, `03d_*`, `03e_*`, `03f_*`  
**Target Git Paths:** `notebooks/02_*`, `src/features/`, `configs/features.yaml`, `data/processed/chicago_feature_meta.json`, `tests/test_leakage.py`, `tests/test_features.py`

## Phase 3 — Early Ablation Audit & Clean Rebuild (2026-12-25)

An early pre-fix notebook (`trancute the row.ipynb`) benchmarked `full_train` (`3.4M` rows, MAE `0.4476`, QWK `0.2753`), `top_350_segs` (`1.35M`, MAE `0.4645`, QWK `0.2543`), and `last_60d_train` (`1.26M`, MAE `0.4487`, QWK `0.2730`). Audit caught **two data-leakage bugs**:
1. Global `p85` free-flow speed was computed across the entire dataset (leaking val/test speeds into train labels).
2. Lags were computed via `.shift()` *after* `dropna()` (shifting across missing hours instead of true clock hours).

Both bugs were eliminated in the clean rebuild `02_chicago_clean_and_prepare.ipynb`:
1. **Dense hourly grid reindexing:** Reindexed every segment onto a dense `(seg_code, hour_idx)` grid **before** shifting so every lag reflects exact clock hours:
   - `lag_1h` missing rate: **`4.53%`**
   - `lag_24h` missing rate: **`3.57%`**
   - `lag_168h` missing rate: **`5.74%`**
2. **Chronological split first:**
   - `train` (`split = 0`, `< 2023-08-04 12:00:00`): **`3,136,640` rows** (`1`: `1,664,023`, `2`: `1,236,567`, `3`: `213,320`, `4`: `18,173`, `5`: `4,557`)
   - `val` (`split = 1`, `2023-08-04 12:00:00` → `< 2023-08-18 12:00:00`): **`293,851` rows** (`1`: `151,843`, `2`: `118,031`, `3`: `21,786`, `4`: `1,756`, `5`: `435`)
   - `test` (`split = 2`, `>= 2023-08-18 12:00:00`): **`397,903` rows** (`1`: `214,007`, `2`: `150,158`, `3`: `30,157`, `4`: `2,985`, `5`: `596`)
3. **Train-only labeling:** Computed per-segment 85th-percentile free-flow speed (`ff_p85`) strictly on `train` (global fallback: **`30.0` mph**). Binned `speed_mean / ff_p85` at `[-inf, 0.35, 0.55, 0.75, 0.90, inf]` → labels **`[5, 4, 3, 2, 1]`** (`1` = free flow, `5` = severe congestion). Dropped `speed_mean` from features immediately.
4. **Saved artifacts:** `chicago_hourly_features.parquet` (`56.6 MB`, **`3,828,394` rows**) and `chicago_feature_meta.json` (`17,384` bytes).

## Feature Evolution (Phase 8 → Phase 11)

### Base `14`-Feature Table (`nowcast_14feat` — Includes Same-Hour Counts)
`seg_code`, `hour`, `dow`, `is_weekend`, `n_valid_10m`, `bus_count_sum`, `message_count_sum`, `lag_1h`, `lag_2h`, `lag_3h`, `lag_24h`, `lag_168h`, `roll_3h_mean`, `roll_24h_mean`.
- **Critical discovery (Phase 7):** `message_count_sum` (`33,760,543` gain) and `bus_count_sum` (`7,650,096` gain) are **same-hour (`t`)** activity counts. Valid for real-time **nowcasting**, **NOT** valid for strict 1-hour-ahead **forecasting**.

### `v1` Forecast (`11` Past-Only Features — Phase 8)
Dropped `message_count_sum`, `bus_count_sum`, and `n_valid_10m` completely to establish the honest 1-hour-ahead baseline.

### `v2` Forecast (`26` Past-Only Features — Phase 8)
Added `15` engineered momentum, road-relative, and cyclical clock features:
- `seg_p85_train` (train-only 85th-percentile `lag_1h` per segment, clipped `>= 1.0`)
- Speed momentum & deviations: `trend_1_2`, `trend_1_3`, `dev_from_24h`, `dev_from_168h`, `dev_from_roll3h`, `dev_from_roll24h`
- Road-relative ratios & missing flag: `lag_1h_ratio`, `roll_3h_ratio`, `lag_168h_ratio`, `lag_1h_isna`
- Cyclical clock curves: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`

### `v3` Max Forecast (`35` Past-Only Features — Phase 9, **FINAL WINNING SET**)
Brought back the dominant activity signals **strictly shifted by 1 exact clock hour (`t-1`)** (gap-safe check: `same seg_code` AND `hour_ts diff == 1h`) plus a **whole-city 1-hour-ago traffic pulse**:
- `msg_cnt_lag1h`, `bus_cnt_lag1h`, `n_valid_lag1h`
- `city_lag1h_msg_sum`, `city_lag1h_bus_sum` (computed at hour `h`, then shifted to `h+1`)
- `city_lag1h_spd_mean`, `city_lag1h_spd_std`, `city_lag1h_slow_frac` (`< 20 mph`)
- `road_vs_city_lag1h` (`lag_1h - city_lag1h_spd_mean`)
- Dropped same-hour columns immediately after shifting so zero future leakage can enter training.

### Native 3-Class Target Mapping (Phases 10–11, **FINAL CHAMPION TARGET**)
Because ~92% of Chicago hours are levels `1–2` and harmless ±2 mph flips dominated 5-class error:
- **`0` = Open** *(old levels 1 & 2; `2,900,590` train rows)*
- **`1` = Busy** *(old level 3; `213,320` train rows)*
- **`2` = Jammed** *(old levels 4 & 5; `22,730` train rows)*

### Rejected `v4` Features (`40` Features — Phase 11 Anti-Leakage Audit)
Added `msg_cnt_lag2h`, `bus_cnt_lag2h`, `msg_cnt_trend`, `bus_cnt_trend`, and **`seg_hour_jam_rate`** (smoothed Bayesian historical jam rate computed **in-sample on `train`**).
- **Result: REJECTED.** Computing `seg_hour_jam_rate` directly on the same `train` rows used to fit the trees caused severe **target-encoding overfitting**: LightGBM stopped early at tree `76` (vs `325` in `v3`) with worse validation log-loss (`0.243217` vs `0.239896`).
- **Permanent engineering rule:** Never compute un-folded in-sample target encodings on `train`.
