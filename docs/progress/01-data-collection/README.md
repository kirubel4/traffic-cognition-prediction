# 01 — Data Collection (Phases 1 & 2)

**Owner:** Member 1 (Dataset Collection & Cleaning)  
**Source Notebook:** [`01_chicago_download_and_aggregate_hourly.ipynb`](https://colab.research.google.com/drive/1AkQNyr6QNaH7ESo9m_kLFy47tyaSuqIu?ouid=101528737074897030283) (originally named `download dataset`)  
**Target Git Paths:** `notebooks/01_*`, `src/ingestion/`, `configs/data.yaml`, `docs/data_dictionary.md`

## Phase 1 — Split-Storage Design & Candidate Dataset Evaluation

1. **Architecture decision:** Because the entire team works on **free-tier Google Colab** (~12–13 GiB RAM, 2 vCPUs), we separated lightweight versioned code/configs/docs (GitHub) from heavy datasets and trained weights (Google Drive `DriveSafe-ML/`). UI, frontend dashboard, and REST API components were explicitly excluded from v1.
2. **Candidate datasets evaluated and why each was kept or skipped:**
   - **Porto Taxi Trajectories (ECML/PKDD 2015):** Skipped as primary benchmark due to lack of pre-defined road segments and large raw size relative to free Colab/Drive limits.
   - **METR-LA (`METR-LA.h5` + `adj_METR-LA.pkl`):** Downloaded and verified (`34,272 × 207` sensors, `2012-03-01` → `2012-06-27`, `~8.11%` missing). Retained only as a potential secondary pipeline check because it covers ~4 months of fixed highway loop detectors rather than urban road segments.
   - **LargeST / Caltrans PeMS (`ca_his_raw_2021.h5`):** Rejected as primary Colab dataset due to multi-GB HDF5 size (`7.23 GB` for one year) and flow-only values without speed.
   - **Smaller Kaggle / UCI / Guangzhou CSVs:** Reviewed for quick smoke tests; lacked the multi-month segment-level speed coverage required.
   - **Chicago Traffic Tracker (`sxs8-h27x`, Historical Congestion Estimates):** **Selected as primary benchmark** — road-segment level, public Socrata API, and provides estimated speed, bus count, and message count across 1,000+ corridors.
     - Portal URL: https://data.cityofchicago.org/Transportation/Chicago-Traffic-Tracker-Historical-Congestion-Esti/sxs8-h27x

## Phase 2 — Google Drive Structure & Raw API Ingestion (2026-12-24 – 2026-12-25)

### Drive Folder Layout Created
- `DriveSafe-ML/data/raw/` — immutable raw Parquet shards
- `DriveSafe-ML/data/processed/` — cleaned hourly table, feature table, and metadata JSON
- `DriveSafe-ML/data/evaluation/` — reserved for external evaluation slices
- `DriveSafe-ML/notebooks/` — versioned Colab notebooks (`01_*` through `05_*`)
- `DriveSafe-ML/model/` — trained `.joblib` checkpoints and `bundles/`
- `DriveSafe-ML/result/` — metric JSONs, comparison CSVs, and `figures/`

### Exact Ingestion Execution (`sxs8-h27x`)
1. **Date window requested:** `2023-03-08T00:00:00` → `2023-09-09T00:00:00` (6 full months of 10-minute segment estimates).
2. **API strategy & error fix:**
   - An initial attempt using server-side `date_trunc_hh` aggregation returned **HTTP 400** from Socrata.
   - Switched to paginated raw pulls with `LIMIT = 50,000` rows per request, plus retry/backoff logic for transient timeouts.
3. **Sharded Parquet writing (Colab RAM safeguard):**
   - Wrote each page immediately to disk as `part_00000.parquet` through `part_00524.parquet` inside `DriveSafe-ML/data/raw/chicago_sxs8_6m_parts/`.
   - Never held all 26.2M rows in RAM simultaneously.
4. **Integrity audit performed:**
   - Total shards verified: **`525`** Parquet files
   - Corrupt/unreadable files: **`0`**
   - Total raw 10-minute rows: **`26,231,538`**
   - Actual timestamp span: **`2023-03-08 00:00:00` → `2023-09-08 12:00:00`**
   - Unique road segments (`segment_id`): **`1,047`**

## Handoff Artifacts
- Raw shards folder: `DriveSafe-ML/data/raw/chicago_sxs8_6m_parts/` (`525` Parquet parts, `26,231,538` rows)
- Notebook moved and renamed to: `DriveSafe-ML/notebooks/01_chicago_download_and_aggregate_hourly.ipynb`
