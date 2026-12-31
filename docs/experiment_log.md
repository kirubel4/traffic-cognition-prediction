# DriveSafe-ML Experiment Log

All test metrics below are evaluated on the strict future **test split** (`397,903` unseen hours, `>= 2023-08-18 12:00:00`) from the Chicago `sxs8-h27x` hourly dataset (`3,828,394` labeled rows across `1,047` road segments; `train`: `3,136,640`, `val`: `293,851`, `test`: `397,903`).

## 5-State Model Progression (Classes 1–5)

| Run / Model | Features | Mode | Size (MB) | Exact / 100 | ±1 / 100 | Jams Caught / 100 | MAE | QWK | Macro F1 | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Persistence (copy last hour) | lag_1h | Rule | — | 54.9 | 94.7 | 20.9 | 0.5100 | 0.2875 | — | Baseline |
| HGB unweighted (`fast60d`) | 14 | Default | 0.30 | 60.8 | — | — | 0.4336 | 0.3159 | — | Baseline |
| HGB balanced (`fast60d`) | 14 | Balanced | 1.11 | 51.6 | — | — | 0.6494 | — | — | Baseline |
| LightGBM `nowcast_14feat` (`full`) | 14 (nowcast) | Tuned `[1,1,2,4,2]` | 4.46 | 63.9 | 96.9 | 36.6 | 0.3961 | 0.4599 | 0.4284 | Reference (nowcast caveat) |
| LightGBM `forecast_11feat` | 11 (past-only) | Tuned `[1,1,2,4,2]` | 4.37 | 62.8 | — | 18.1 | 0.4115 | 0.4103 | — | Superseded |
| LightGBM `v2` Regressor | 26 (past-only) | Rounded | 4.86 | 62.2 | **98.1** | 7.7 | 0.3989 | — | — | Superseded |
| LightGBM `v2` Classifier | 26 (past-only) | Jam Alert | 6.95 | 63.3 | — | 32.0 | 0.4063 | — | — | Superseded |
| LightGBM `v3 Max Forecast` | 35 (past-only) | Default | 14.72 | 63.9 | 97.2 | — | 0.3940 | — | — | Reference (5-state) |
| LightGBM `v3 Max Forecast` | 35 (past-only) | Balance `[1,1,2,5,2]` | 14.72 | 63.3 | — | — | — | 0.4298 | 0.3950 | Reference (5-state) |
| LightGBM `v3 Max Forecast` | 35 (past-only) | Alert `[1,1,1,28,40]` | 14.72 | 62.0 | — | **53.8** | — | — | — | Reference (5-state) |

## Key Diagnostic Findings (Member 4)

- **Nowcast-vs-Forecast Caveat:** Top 5 gain features in `nowcast_14feat` were `message_count_sum` (`33,760,543`), `bus_count_sum` (`7,650,096`), `lag_168h` (`5,385,756`), `lag_24h` (`4,459,585`), and `seg_code` (`3,434,770`). Same-hour traffic count signals are unavailable in real forecasting, which motivated the strict 35 past-only `v3` feature set.
- **Operational Slices (`nowcast_14feat`, tuned):** `Weekday_PM_Rush_16_18` (`38,949` rows, `784` C4–5) achieved QWK `0.5387`, Macro F1 `0.4439`, C4–5 recall `0.4120`, MAE `0.4501`. `Weekday_AM_Rush_07_09` achieved QWK `0.4804`, off-by-1 `0.9768`.
- **Error Pattern:** Confusion matrix showed `20%` of True `4` and `23%` of True `5` hours were predicted as class `1` (severe jams misclassified as free flow under class imbalance).

## 3-State Evaluation: Open / Busy / Jammed

| Model | Mode | Multipliers | Exact / 100 | Open / 100 | Busy / 100 | Jammed / 100 | False Jam / 100 Normal | QWK | Macro F1 | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Wrapped `v3` 5-state | Default | `[1, 1, 1]` | 92.0 | 99.4 | 10.8 | 15.3 | 0.1 | 0.2477 | 0.4587 | Reference |
| Wrapped `v3` 5-state | Balance | `[1, 3, 6]` | 90.6 | 96.3 | 28.9 | 24.5 | 0.4 | 0.3688 | 0.5246 | Reference |
| Wrapped `v3` 5-state | Alert | `[1, 1, 50]` | 88.5 | 95.8 | 4.0 | 57.9 | 5.2 | 0.2738 | 0.3931 | Reference |
| **`v3 Native-3`** (`325` trees, `6.28 MB`) | **Default** | `[1.0, 1.0, 1.0]` | **92.0** | **99.4** | 11.2 | 15.1 | **0.1** | 0.2482 | 0.4613 | **Champion** |
| **`v3 Native-3`** (`325` trees, `6.28 MB`) | **Balance** | `[1.0, 3.0, 6.0]` | **90.6** | **96.3** | **29.0** | 25.5 | **0.4** | **0.3702** | **0.5287** | **Champion** |
| **`v3 Native-3`** (`325` trees, `6.28 MB`) | **Jam Alert** | `[1.0, 1.5, 50.0]` | 88.0 | 95.0 | 7.2 | **60.6** | 5.8 | 0.2736 | 0.4078 | **Champion** |
| `v4` LightGBM only (`40` feat, `76` trees) | Default | `[1, 1, 1]` | 91.9 | 99.5 | 10.0 | 12.5 | 0.1 | 0.2197 | 0.4441 | Rejected |
| `v4` XGBoost only (`40` feat, `3.40 MB`) | Default | `[1, 1, 1]` | 91.9 | 99.6 | 9.0 | 13.5 | 0.1 | 0.2122 | 0.4439 | Rejected |
| `v4` Blend (85% LGB + 15% XGB) | Default | `[1, 1, 1]` | 91.9 | 99.5 | 9.8 | 12.6 | 0.1 | 0.2171 | 0.4436 | Rejected |
| `v4` Blend (85% LGB + 15% XGB) | Balance | `[1.0, 3.5, 6.0]` | 90.2 | 95.8 | 31.1 | 22.0 | 0.4 | 0.3599 | 0.5207 | Rejected |
| `v4` Blend (85% LGB + 15% XGB) | 65+ Alert | `[1.0, 3.0, 70.0]` | 85.7 | 91.9 | 14.2 | 56.9 | 7.8 | 0.2352 | 0.4181 | Rejected |

## Why `v3 Native-3` Is the Final Champion

- **Lower validation log-loss:** `0.239896` (`325` trees) vs. `0.243217` (v4 LGB), `0.244721` (v4 XGB), and `0.243150` (v4 blend).
- **No target-encoding leakage:** `v4` introduced an in-sample `seg_hour_jam_rate` feature that caused early stopping at `76` trees and degraded Alert performance (`56.9/100` jams caught, `7.8/100` false jams vs. `60.6/100` and `5.8/100` for `v3 Native-3`).
- **Smaller packaged footprint:** `6.28 MB` model (`v3_native3_forecast_v1` bundle with `45.8 KB` metadata JSON).

## Generated Figures

- `results/figures/drivesafe_5state_model_progression.png`
- `results/figures/drivesafe_3state_champion_comparison_v2.png`
