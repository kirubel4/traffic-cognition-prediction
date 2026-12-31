# 02 — Preprocessing & Cleaning (Phases 2 & 3)

**Owner:** Member 1 (Dataset Collection & Cleaning)  
**Source Notebooks:** [`01_chicago_download_and_aggregate_hourly.ipynb`](https://colab.research.google.com/drive/1AkQNyr6QNaH7ESo9m_kLFy47tyaSuqIu?ouid=101528737074897030283) and [`02_chicago_clean_and_prepare.ipynb`](https://colab.research.google.com/drive/1hXgvEn-OI6ZGI1HW2T8BPYa-iit_Qh1z?ouid=101528737074897030283)  
**Target Git Paths:** `src/preprocessing/`, `configs/data.yaml`, `docs/data_dictionary.md`

## Step-by-Step Cleaning & Hourly Aggregation

1. **Sentinel handling (`-1` speed values):**
   - Chicago `sxs8-h27x` encodes missing/no-reading speed estimates as **`-1`**.
   - Converted all `-1` speed sentinels to **`NaN`** before computing means so missing pings never drag down hourly average speeds.
2. **Shard-by-shard hourly aggregation:**
   - Processed all `525` raw 10-minute Parquet shards incrementally to stay well below free-tier Colab's ~12–13 GiB RAM ceiling.
   - Grouped observations into clock-hour buckets (`hour_ts`) per road segment (`segment_id`), computing:
     - `speed_mean` (mean of valid non-sentinel speeds)
     - `n_valid_10m` (count of valid 10-minute readings inside that hour)
     - `bus_count_sum` (total bus count reported in that hour)
     - `message_count_sum` (total GPS message pings in that hour)
3. **Output hourly dataset stats:**
   - **`chicago_sxs8_6m_hourly.parquet`:** **`21.8 MiB`** (`22,817,516` bytes), **`4,584,813` rows**
   - **`chicago_sxs8_6m_hourly.csv`:** `261.9 MiB` (`274,651,674` bytes), `4,584,813` rows (kept only as backup; **Parquet is used exclusively in Colab**)
   - Unique segments: **`1,047`**
   - Time range: **`2023-03-08 00:00:00` → `2023-09-08 12:00:00`**
   - Null `speed_mean` rate: **`16.50%`** (hours with zero valid bus speed readings)
4. **Drive organization:**
   - Moved `chicago_sxs8_6m_hourly.parquet` and `.csv` from My Drive root into `DriveSafe-ML/data/processed/`.

## Data Quality Audits in `02_chicago_clean_and_prepare.ipynb`

1. **Deduplication check:** Verified **`0` duplicate `(segment_id, hour_ts)` rows**.
2. **Physical speed bounds check:** Checked for impossible speeds (`< 0` mph or `> 85` mph); **`0` out-of-range rows** flagged.
3. **Memory-safe dtype downcasting:**
   - `seg_code`: `int16` (compact encoding of `1,047` string segment IDs)
   - Calendar, counts, labels, split flags: `int8`
   - Speeds, lags, rolling means, engineered ratios/trends: `float32`
4. **Null-target filtering:** Dropped rows with missing `speed_mean` **only after** reindexing onto a dense hourly grid (detailed in [`03-feature-engineering/`](../03-feature-engineering/README.md)), leaving **`3,828,394`** labeled hourly rows.

## Key Engineering Rules Established
- **Never read the 261.9 MiB CSV in Colab** when the `21.8 MiB` Parquet loads ~10× faster and preserves exact dtypes.
- **Keep external city benchmarks isolated** from any future local/pilot Addis datasets.
