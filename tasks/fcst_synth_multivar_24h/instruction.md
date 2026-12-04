# Multivariate 24-Hour Rolling-Origin Forecasting (`ts-code`)

Develop and deliver an offline forecasting algorithm in `/workspace/solution/model.py` (with any trained weights/scalers stored in `/workspace/solution/artifacts/`).

## Available Data
- `/data/train.parquet`: `1200` hourly rows with columns `series_id`, `timestamp`, `target`, `past_cov_temp` (observed ONLY in history), and known future covariates (`future_cov_hour_sin`, `future_cov_hour_cos`, `future_cov_dow_sin`, `future_cov_is_event`).
- `/data/metadata.json`: Schema and horizon (`24` hours).

## Delivery Contract (`/workspace/solution/model.py`)
Export a class `TimeSeriesSolution` implementing `load(self, artifacts_dir: Path)` and `predict(self, history_df, future_df, metadata) -> pd.DataFrame` returning `[series_id, timestamp, y_pred]`.

## Strict Verifier Guards
Your delivered `/workspace/solution` is copied into a clean isolated verifier container and evaluated across `4` hidden rolling-origin 24h windows using an unprivileged worker:
1. **Determinism**: identical window inputs must yield identical predictions (`< 1e-6`).
2. **Causal Canary Test**: perturbing `future_df` covariates at $t > t_c$ MUST NOT alter predictions for $t \le t_c$ (no global scaling or bidirectional rolling over `future_df`!).
3. **Dual-Baseline Reward**: scored via MASE normalized against seasonal-24 Naive (`0.15`) and a Strong engineering baseline (`0.75`); beating Strong climbs smoothly toward `1.0`.
