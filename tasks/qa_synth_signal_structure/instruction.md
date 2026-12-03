# Time-Series Signal & Regime Diagnostic QA

You are given an 8-channel hourly sensor dataset (`4800` rows) at `/data/series.parquet` along with `/data/metadata.json`.
Use Python analysis (signal processing, statistical tests, and optional diagnostic plots saved to `/workspace/plots/`) to answer all 5 questions below and write your final structured JSON to `/workspace/answer.json`.

## Questions
1. **`ch3_secondary_period_hours`** *(number)*: Channel `ch_3` contains missing values (`NaN`), noise, a dominant 24-hour diurnal cycle, and one hidden non-harmonic secondary periodic component (period between 30 and 150 hours). What is the secondary period in hours?
2. **`ch1_changepoint_idx`** *(integer)*: Channel `ch_1` has strong daily/weekly seasonality hiding a single step mean-shift regime change. At what integer `step_idx` does the regime shift occur?
3. **`target_driver_channel`** *(string)*: Which channel among `ch_0`..`ch_7` is the primary causal lead-lag driver of `target` (for lag $k \in [1, 48]$ hours, i.e., channel leads target)?
4. **`target_driver_lag_steps`** *(integer)*: By how many hourly steps $k \in [1, 48]$ does `target_driver_channel` lead `target`?
5. **`flatline_channels`** *(list of strings)*: Which channel(s) among `ch_0`..`ch_7` suffer a sensor flatline freeze (at least 15 consecutive identical non-NaN values)?

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "ch3_secondary_period_hours": 0.0,
    "ch1_changepoint_idx": 0,
    "target_driver_channel": "ch_0",
    "target_driver_lag_steps": 0,
    "flatline_channels": []
  },
  "notes": "Brief summary of your analytical findings"
}
```
