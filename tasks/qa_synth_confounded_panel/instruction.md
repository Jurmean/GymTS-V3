# Confounded Multi-Store Panel Attribution QA (Simpson's Paradox Audit)

You are given 4 daily retail panel tables over `365` days (`day_idx` `0..364`) across `24` stores in `4` regions:
- `/data/sales.parquet` (`store_id`, `date`, `day_idx`, `sales`)
- `/data/promos.parquet` (`store_id`, `date`, `day_idx`, `is_promo`)
- `/data/weather.parquet` (`date`, `day_idx`, `region`, `weather_index`)
- `/data/store_meta.parquet` (`store_id`, `region`, `base_sales`)

Warning: **Naive before-vs-after sales comparisons are heavily confounded** by regional weather shocks and drastic shifts in promotion frequency! Some stores suffered a **true structural sales degradation** starting on the same day in the second half of the year (partially masked by increased promotions), while another store suffered the **largest apparent raw H2-vs-H1 sales drop purely due to confounding (promotions + weather)** with **zero** true structural degradation.

Join all tables and perform controlled panel/regression analysis in Python to answer the 4 questions and write `/workspace/answer.json`.

## Questions
1. **`true_degraded_stores`** *(list of strings)*: All `store_id`s that experienced a genuine structural sales drop after controlling for store baseline, day-of-week seasonality, promotions (`is_promo`), and regional weather (`weather_index`).
2. **`degradation_start_day`** *(integer)*: The `day_idx` when the true structural degradation began.
3. **`controlled_drop_pct`** *(float)*: The average true controlled percentage sales drop (positive number, e.g. `20.0` for a 20% drop) on `true_degraded_stores` after `degradation_start_day`.
4. **`most_confounded_decoy_store`** *(string)*: The store with the largest raw percentage drop in mean sales from H1 (`day_idx < 180`) to H2 (`day_idx >= 180`) among stores that have **no** true structural degradation.

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "true_degraded_stores": [],
    "degradation_start_day": 0,
    "controlled_drop_pct": 0.0,
    "most_confounded_decoy_store": "store_00"
  },
  "notes": "Brief panel attribution summary"
}
```
