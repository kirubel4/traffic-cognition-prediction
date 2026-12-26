# Storage Sync Guide (GitHub ↔ Google Drive)

Heavy datasets and model checkpoints are stored in Google Drive (`DriveSafe-ML/`) instead of Git.

## Canonical Drive Folders
- **Root (`DriveSafe-ML/`):** https://drive.google.com/drive/folders/1kPu5OHPhIU8fibMvNMJup8NLCIddzqDr
- **Raw (`data/raw/`):** https://drive.google.com/drive/folders/1T9QqT3-Ktejes_obauh8ePmsdX4vr4zE
- **Processed (`data/processed/`):** https://drive.google.com/drive/folders/15FBj0B0L3fUafjCvM0CqqTxM3pgB9wZj
- **Evaluation (`data/evaluation/`):** https://drive.google.com/drive/folders/1rcXzGfDVU3blsJ5rfDxRWnD82qyTGpym
- **Notebooks (`notebooks/`):** https://drive.google.com/drive/folders/1zcwLyVmTSVSYCbo0lbEuCjUuzslmlvjk
- **Models (`model/`):** https://drive.google.com/drive/folders/1NRAhBt1wIC2sojOr4Zt0dwoXAAH_NCaZ
- **Results (`result/`):** https://drive.google.com/drive/folders/1w9eceMNq93jWi1KYe5pmZonuBhe1exdM

## Drive Artifact Manifest

| Artifact | Drive Folder | Size | Rows | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `chicago_sxs8_6m_parts/` | `data/raw/` | 525 shards | `26,231,538` | Raw 10-min Chicago `sxs8-h27x` shards |
| `chicago_sxs8_6m_hourly.parquet` | `data/processed/` | 21.8 MiB | `4,584,813` | Preferred hourly archive |
| `chicago_sxs8_6m_hourly.csv` | `data/processed/` | 261.9 MiB | `4,584,813` | CSV export (avoid loading in Colab RAM) |
| `chicago_hourly_features.parquet` | `data/processed/` | 56.6 MB | `3,828,394` | Clean downcast feature table (use for training) |
| `chicago_feature_meta.json` | `data/processed/` *(also in Git)* | 17.4 KB | — | Splits, class counts, lag missing rates, `seg_to_code` |

## Naming Rule for New Runs
Name saved checkpoints and metric files with `YYYYMMDD_<dataset>_<model>_<tag>` (for example, `20261226_chicago_hgb_balanced.joblib`). Never overwrite a previously logged run.
