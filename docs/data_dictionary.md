# Data Dictionary — Chicago `sxs8-h27x` (6-Month Slice)

**Source:** [Chicago Traffic Tracker – Historical Congestion Estimates by Segment (`sxs8-h27x`)](https://data.cityofchicago.org/Transportation/Chicago-Traffic-Tracker-Historical-Congestion-Esti/sxs8-h27x)  
**Coverage:** `2023-03-08 00:00:00` → `2023-09-08 12:00:00` across `1,047` unique road segments.

## Raw Shards (`data/raw/chicago_sxs8_6m_parts/part_00000.parquet`–`part_00524.parquet`)
Total: `26,231,538` rows (525 shards, 0 corrupt files).

| Column | Raw Dtype | Description |
| :--- | :--- | :--- |
| `segment_id` | string | Unique traffic segment identifier |
| `time` | string | 10-minute observation timestamp (ISO-8601) |
| `speed` | string | Estimated speed in mph (`-1` = no estimate / missing) |
| `bus_count` | string | Number of buses tracked in the segment |
| `message_count` | string | Number of GPS messages received in the slot |

## Processed Feature Table (`data/processed/chicago_hourly_features.parquet`)
Total: `3,828,394` labeled rows (`0` duplicates, `0` out-of-range speeds `< 0` or `> 85` mph).

| Column | Dtype | Description |
| :--- | :--- | :--- |
| `seg_code` | `int16` | Compact integer ID mapped via `chicago_feature_meta.json` (`seg_to_code`) |
| `hour_ts` | `datetime64` | Hour-floored timestamp (used for splitting only; **exclude from `FEATURES`**) |
| `hour` | `int8` | Hour of day (`0`–`23`) |
| `dow` | `int8` | Day of week (`0` = Monday, `6` = Sunday) |
| `is_weekend` | `int8` | `1` if Saturday/Sunday, else `0` |
| `n_valid_10m` | `int8` | Count of valid 10-minute speed readings in that hour |
| `bus_count_sum` | `float32` | Total buses observed during the hour |
| `message_count_sum` | `float32` | Total messages observed during the hour |
| `lag_1h`, `lag_2h`, `lag_3h` | `float32` | Segment `speed_mean` shifted by 1, 2, 3 true clock hours (`lag_1h` missing: `4.53%`) |
| `lag_24h`, `lag_168h` | `float32` | Segment `speed_mean` shifted by 24h (`3.57%` missing) and 7 days (`5.74%` missing) |
| `roll_3h_mean`, `roll_24h_mean` | `float32` | Past-only rolling mean speeds (shifted by 1 hour to prevent leakage) |
| `y` | `int8` | Target congestion level (`1` = free flow, `5` = severe congestion) |
| `split` | `int8` | Chronological split tag: `0` = train, `1` = val, `2` = test |

## Target Definition & Split Balance (`train`-only p85 free flow = `30.0` mph global fallback)
Speed ratio `speed_mean / free_flow_p85` binned at `[-inf, 0.35, 0.55, 0.75, 0.90, inf]` → `[5, 4, 3, 2, 1]`.

| Split | Date Range | Total Rows | Class 1 | Class 2 | Class 3 | Class 4 | Class 5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` (`0`) | `< 2023-08-04 12:00:00` | `3,136,640` | `1,664,023` | `1,236,567` | `213,320` | `18,173` | `4,557` |
| `val` (`1`) | `2023-08-04 12:00` → `< 2023-08-18 12:00` | `293,851` | `151,843` | `118,031` | `21,786` | `1,756` | `435` |
| `test` (`2`) | `>= 2023-08-18 12:00:00` | `397,903` | `214,007` | `150,158` | `30,157` | `2,985` | `596` |
