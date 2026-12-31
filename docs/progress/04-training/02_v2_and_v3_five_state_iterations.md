# Training Doc 2: `v2` & `v3` Five-State Forecast Iterations

Once `forecast_11feat` showed how hard pure 1-hour-ahead forecasting is without same-hour counts, we expanded the feature set strictly using past-only information.

## `v2` Forecast Upgrade (`26` Past-Only Features)

- **Models trained:**
  - **`v2` Regressor** (`4.86 MB`, `998` trees): rounded predictions achieved **`98.1/100` ±1 accuracy** (our highest ±1 score ever) and MAE `0.3989`, `62.2/100` exact—**but caught only `7.7/100` severe jams**.
  - **`v2` Classifier** (`6.95 MB`, `325` trees): jam alert mode reached `63.3/100` exact and **`32.0/100` jams caught** (nearly 2× better than `forecast_11feat`'s `18.1/100`!), MAE `0.4063`.
- **Key lesson & trade-off:** Regression minimizes average squared/absolute error by pulling predictions safely toward the dominant normal classes (1–2), which crushes rare jam recall (`7.7/100`). Classification outputs calibrated class probabilities (`p_1..p_5`), allowing downstream operating-mode thresholds to catch far more jams.
- **Consequences if we had kept regression:** Almost zero advance warning during real severe jams—making the model practically useless for traffic alerting.

## `v3 Max Forecast` 5-Class (`35` Past-Only Features)

- **Notebook:** [03d_chicago_lgbm_v3_max_forecast.ipynb](https://colab.research.google.com/drive/1E1yx891AHOWyP_glwLh_CgZc1Sw922ld?ouid=101528737074897030283) | **Metrics:** [v3 5-state JSON](https://drive.google.com/file/d/1DTxcJ-_AupZ14YrZoz5hMdMIZnYEP_we/view?usp=drivesdk).
- **Model specs:** `14.72 MB`, `479` trees, `valid multi_logloss: 0.7711`, trained on all `35` past-only features (adding cyclical time, lagged counts, trends/deviations, normalized ratios, and city-wide lag-1h context).
- **Test results (`397,903` unseen hours):**
  - Default mode: `63.9/100` exact, `97.2/100` ±1, MAE `0.3940` (matched `nowcast_14feat` exact accuracy *without* using any same-hour data!).
  - Balance `[1,1,2,5,2]`: `63.3/100` exact, QWK `0.4298`, Macro F1 `0.3950`.
  - Alert `[1,1,1,28,40]`: `62.0/100` exact, **`53.8/100` jams caught**.
- **Trade-off leading to `v3 Native-3`:** At `14.72 MB`, the 5-class model was spending significant tree capacity distinguishing tiny adjacent sub-classes (`1` vs `2` and `4` vs `5`) rather than focusing directly on the actionable 3-state decision (`Open / Busy / Jammed`).
