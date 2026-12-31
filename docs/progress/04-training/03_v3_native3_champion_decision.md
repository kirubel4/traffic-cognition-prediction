# Training Doc 3: `v3 Native-3` Final Champion Decision

## Goal
Train a direct 3-class model (`0 = Open`, `1 = Busy`, `2 = Jammed`) using our proven leak-free `35` past-only features so the model optimizes probability calibration directly for the operational congestion states operators act upon.

## Exact Training Evidence
- **Notebook:** [03d_chicago_lgbm_v3_max_forecast_3state_metrics.ipynb (24.3 KB copy)](https://colab.research.google.com/drive/10iWS_bTnmjOUcKFs6QoyyNLWjfaGGmAM?ouid=101528737074897030283)
- **Saved weights (Drive):** `DriveSafe-ML/model/20261230_chicago_lgbm_v3_native3_forecast.joblib` (**`6.28 MB`**)
- **Metrics JSON:** [20261230_chicago_lgbm_v3_native3_forecast_metrics.json](https://drive.google.com/file/d/13-wxWojHNJlNM3KQDY-tkceZij-HYYyo/view?usp=drivesdk)
- **Environment:** `lightgbm==4.6.0`, Colab CPU (~11.5 GiB free RAM initially)
- **Native 3-class train counts:** `0`: `2,900,590` | `1`: `213,320` | `2`: `22,730`
- **Training curve:** `best_iteration = 325` (`early_stopping = 40`), **`valid multi_logloss = 0.239896`**
- **Runtime & memory:** **`933.3s`** (~15.5 min); peak RSS **`2,608.7 MB`** (`9,830.2 MB` still available after fit)

## Why We Chose `v3 Native-3` Over Wrapped 5-State `v3`

| Comparison | Wrapped 5-State `v3` | **`v3 Native-3` (Champion)** | Gain / Change |
| :--- | :---: | :---: | :--- |
| Model size | `14.72 MB` | **`6.28 MB`** | **−57% smaller** |
| Trees (`best_iteration`) | `479` | **`325`** | Faster inference |
| Balance QWK | `0.3688` | **`0.3702`** | **+0.0014** |
| Balance Macro F1 | `0.5246` | **`0.5287`** | **+0.0041** |
| Balance Jammed caught | `24.5/100` | **`25.5/100`** | **+1.0 / 100 jams** |
| Alert Jammed caught | `57.9/100` | **`60.6/100`** | **+2.7 / 100 jams** |
| Alert Busy caught | `4.0/100` | **`7.2/100`** | **+3.2 / 100 busy** |

- **What we gained:** Better calibration, higher jam recall across both `balance` and `jam_alert`, smaller deployment footprint (`6.28 MB`), and simpler downstream packaging.
- **What we might lose:** Fine-grained 5-level distinctions (`1` vs `2` and `4` vs `5`), and a tiny increase in Alert false jams (`5.8/100` vs `5.2/100` normal hours).
- **Consequences if we had NOT switched:** Shipping the `14.72 MB` wrapped 5-state model would consume over 2× the memory/storage while catching fewer jams in both `balance` and `jam_alert` modes.
