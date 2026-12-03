# Time-Series Data Quality & Look-Ahead Leakage Audit QA

Before building a forecasting model on `/data/dataset.parquet` (`3600` hourly rows, `target` + `feat_00`..`feat_09`), perform a rigorous Python audit (you may save diagnostic plots to `/workspace/plots/`) and write your findings to `/workspace/answer.json`.

## Questions
1. **`lookahead_columns`** *(list of strings)*: Some features are legitimate lagged predictors (correlating most strongly with past `target(t - k)`), while others secretly suffer from **future look-ahead leakage** (peaking sharply at positive future lead `corr(feat[t], target[t + k])` for $k \in [1, 24]$). Identify all look-ahead leaking feature columns.
2. **`strongest_leak_lead_steps`** *(integer)*: For the strongest look-ahead leaking feature, by how many forward steps $k \ge 1$ does it peek into future `target(t + k)`?
3. **`missing_burst_interval`** *(`[start_idx, end_idx]`)*: Find the `[start_idx, end_idx]` (half-open step indices) of the longest contiguous blackout interval where **all 10 features** are simultaneously `NaN`.
4. **`volatility_ratio_post_vs_pre`** *(float)*: After removing the 24-hour diurnal cycle from `target`, `target` undergoes a single volatility regime shift in the second half of the series. Compute the ratio $\sigma_{\text{post}} / \sigma_{\text{pre}}$ of the deseasonalized target standard deviation after vs. before the regime shift.

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "lookahead_columns": [],
    "strongest_leak_lead_steps": 0,
    "missing_burst_interval": [0, 1],
    "volatility_ratio_post_vs_pre": 1.0
  },
  "notes": "Brief summary of your audit"
}
```
