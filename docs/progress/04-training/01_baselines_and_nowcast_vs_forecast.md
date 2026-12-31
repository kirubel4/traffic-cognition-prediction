# Training Doc 1: Baselines & the Nowcast-vs-Forecast Split

## Why We Started With Fast Baselines (`fast60d`)

Before spending 15+ minutes training deep multi-class gradient-boosted trees on 3.1M rows, we followed a disciplined ML engineering rule: establish **cheap, trustworthy lower bounds** first.

| Baseline | Features | Size (MB) | Exact / 100 | ±1 / 100 | Jams Caught / 100 | MAE | QWK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Persistence** (`copy last hour`) | `lag_1h` | — | `54.9` | `94.7` | `20.9` | `0.5100` | `0.2875` |
| **HGB unweighted** (`fast60d`) | 14 | `0.30` | `60.8` | — | — | `0.4336` | `0.3159` |
| **HGB balanced** (`fast60d`) | 14 | `1.11` | `51.6` | — | — | `0.6494` | — |

### Decision: Measure Persistence First
- **What we gained:** A clear sanity check—any real ML model *must* meaningfully beat copying last hour (`54.9/100` exact, MAE `0.5100`, QWK `0.2875`).
- **What we might lose:** Nothing beyond a few minutes of setup.
- **Consequences if we had NOT done this:** We would have had no objective way to prove our LightGBM models actually learned congestion dynamics beyond repeating the previous hour.

### Decision: Switch From `HistGradientBoostingClassifier` to LightGBM
- **Why:** HGB failed on native categorical encoding with `cardinality 1045 > max_bins 255`. Forcing `categorical_features=None` treated arbitrary integer segment IDs as ordered numbers, hurting accuracy. LightGBM handles high-cardinality `category` columns natively and uses memory efficiently on 3.1M+ rows.
- **Trade-off:** Adds an external dependency (`lightgbm==4.6.0`), but eliminates cardinality hacks and yields much stronger QWK and calibration.

## Nowcast (`14feat`) vs. Forecast (`11feat`)

When Member 4 analyzed gain-based feature importance on `LGBM nowcast_14feat` (`full`, `4.46 MB`, `201` trees, tuned `[1,1,2,4,2]`: `63.9/100` exact, `36.6/100` jams, MAE `0.3961`, QWK `0.4599`, Macro F1 `0.4284`), the top two features were **same-hour** `message_count_sum` (`33,760,543`) and `bus_count_sum` (`7,650,096`).

Dropping those 3 same-hour columns produced `forecast_11feat` (`4.37 MB`, `205` trees), whose jam detection fell sharply (`18.1/100` jams, QWK `0.4103`, MAE `0.4115`). That honest gap proved we needed richer **past-only** features (`v2` and `v3`) rather than relying on live same-hour counts.
