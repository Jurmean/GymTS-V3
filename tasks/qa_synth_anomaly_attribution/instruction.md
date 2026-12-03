# Multi-Entity Cascading Anomaly Attribution QA

You are given minute-level telemetry for `12` microservices (`2000` steps each) in `/data/metrics.parquet` with columns `series_id`, `timestamp`, `step_idx`, `latency_ms`, `error_rate`, `cpu_pct`.
One major cascading latency/error incident occurs during the window (ignore benign scheduled single-metric CPU batch jobs that do not elevate latency or error rate).

Use Python analysis (and optional diagnostic plots saved to `/workspace/plots/`) to answer the 4 questions below and write `/workspace/answer.json`.

## Questions
1. **`root_entity`** *(string)*: Which service is the root cause (the earliest sustained latency + error-rate anomaly onset in the cascading incident)?
2. **`affected_entities`** *(list of strings)*: List all services (including the root entity) that experience sustained elevated `latency_ms` AND `error_rate` during the cascading incident.
3. **`incident_interval`** *(`[start_idx, end_idx]`)*: The `[start_idx, end_idx]` step range of the primary incident on the root entity.
4. **`root_peak_latency_zscore`** *(float)*: The peak standardized latency z-score of `root_entity` during the incident (relative to its normal baseline mean and std).

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "root_entity": "svc_...",
    "affected_entities": [],
    "incident_interval": [0, 1],
    "root_peak_latency_zscore": 0.0
  },
  "notes": "Brief attribution explanation"
}
```
