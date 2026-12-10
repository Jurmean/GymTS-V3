"""Structured statistical time-series diagnostics for GymTS verifiers and local agent validation.

Computes deterministic, domain-native time-series error anatomy:
- Forecasting: cross-window stability & drift slope, horizon decay profile e(h),
  residual bias / lag-1 & seasonal ACF, per-series breakdown, and actionable flags.
- Anomaly Detection: normal-vs-anomaly score separation, point F1, and episode-level
  recall & early-detection delay at 1% normal FPR (avoiding Point-Adjust inflation).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from gymts.reward import compute_metric


def _safe_acf(x: np.ndarray, lag: int) -> float | None:
    x = np.asarray(x, dtype=float)
    if lag <= 0 or len(x) <= lag + 2:
        return None
    x0 = x[:-lag] - np.mean(x[:-lag])
    x1 = x[lag:] - np.mean(x[lag:])
    denom = float(np.sqrt(np.dot(x0, x0) * np.dot(x1, x1)))
    if denom < 1e-12 or not math.isfinite(denom):
        return None
    val = float(np.dot(x0, x1) / denom)
    return round(val, 4) if math.isfinite(val) else None


def compute_forecast_diagnostics(
    window_records: list[dict[str, Any]],
    primary_metric: str,
    mase_scale: float = 1.0,
    seasonality: int = 24,
) -> dict[str, Any]:
    """Compute structured diagnostics across rolling-origin forecasting windows.

    Each item in `window_records` must contain:
      - window: int
      - series_id: np.ndarray
      - timestamp: np.ndarray
      - y_true: np.ndarray
      - y_pred: np.ndarray
    """
    if not window_records:
        return {}

    per_window: list[dict[str, Any]] = []
    step_abs_errors: dict[int, list[float]] = {}
    all_frames: list[pd.DataFrame] = []

    for rec in window_records:
        k = int(rec["window"])
        yt = np.asarray(rec["y_true"], dtype=float)
        yp = np.asarray(rec["y_pred"], dtype=float)
        resid = yt - yp
        w_score = compute_metric(yt, yp, primary_metric, mase_scale=mase_scale)
        per_window.append(
            {
                "window": k,
                "score": round(float(w_score), 6),
                "mae": round(float(np.mean(np.abs(resid))), 6),
                "bias": round(float(np.mean(resid)), 6),
            }
        )

        wdf = pd.DataFrame(
            {
                "window": k,
                "series_id": rec["series_id"],
                "timestamp": pd.to_datetime(rec["timestamp"]),
                "y_true": yt,
                "y_pred": yp,
                "resid": resid,
                "abs_err": np.abs(resid),
            }
        )
        all_frames.append(wdf)

        # Compute step offset h = 1..H within each (window, series_id)
        for _, sgrp in wdf.sort_values("timestamp").groupby("series_id", sort=False):
            errs = sgrp["abs_err"].to_numpy(dtype=float)
            for h_idx, e_val in enumerate(errs, start=1):
                step_abs_errors.setdefault(h_idx, []).append(float(e_val))

    w_scores = np.array([w["score"] for w in per_window], dtype=float)
    w_mean = float(np.mean(w_scores))
    w_std = float(np.std(w_scores, ddof=0))
    w_cv = float(w_std / max(abs(w_mean), 1e-9))
    if len(w_scores) >= 2:
        x_idx = np.arange(len(w_scores), dtype=float)
        drift_slope = float(np.polyfit(x_idx, w_scores, 1)[0])
    else:
        drift_slope = 0.0
    worst_win = int(per_window[int(np.argmax(w_scores))]["window"])

    # Horizon decay profile e(h)
    max_h = max(step_abs_errors) if step_abs_errors else 0
    mae_by_step = [round(float(np.mean(step_abs_errors[h])), 5) for h in range(1, max_h + 1)]
    if max_h >= 3:
        t1 = max(1, max_h // 3)
        t2 = max(t1 + 1, (2 * max_h) // 3)
        early_mae = float(np.mean(mae_by_step[:t1]))
        mid_mae = float(np.mean(mae_by_step[t1:t2]))
        late_mae = float(np.mean(mae_by_step[t2:]))
    elif max_h > 0:
        early_mae = mid_mae = late_mae = float(np.mean(mae_by_step))
    else:
        early_mae = mid_mae = late_mae = 0.0
    late_to_early = float(late_mae / max(early_mae, 1e-9))

    # Residual anatomy on per-series ordered residuals across evaluated timestamps
    cat_df = pd.concat(all_frames, ignore_index=True)
    all_resid = cat_df["resid"].to_numpy(dtype=float)
    mean_bias = float(np.mean(all_resid))
    resid_std = float(np.std(all_resid, ddof=0))
    rel_bias = float(abs(mean_bias) / max(resid_std, 1e-9))

    acf1_list: list[float] = []
    acf_seas_list: list[float] = []
    per_series: dict[str, dict[str, float]] = {}

    for sid, sgrp in cat_df.groupby("series_id", sort=True):
        # Average overlapping timestamps if step_size < horizon, preserving chronological order
        ordered = sgrp.groupby("timestamp", as_index=False)[["y_true", "y_pred", "resid"]].mean().sort_values("timestamp")
        r = ordered["resid"].to_numpy(dtype=float)
        a1 = _safe_acf(r, 1)
        if a1 is not None:
            acf1_list.append(a1)
        if seasonality > 1:
            aseas = _safe_acf(r, seasonality)
            if aseas is not None:
                acf_seas_list.append(aseas)

        s_score = compute_metric(
            sgrp["y_true"].to_numpy(dtype=float),
            sgrp["y_pred"].to_numpy(dtype=float),
            primary_metric,
            mase_scale=mase_scale,
        )
        per_series[str(sid)] = {
            "score": round(float(s_score), 6),
            "mae": round(float(np.mean(np.abs(sgrp["resid"]))), 6),
            "bias": round(float(np.mean(sgrp["resid"])), 6),
        }

    acf_lag1 = round(float(np.mean(acf1_list)), 4) if acf1_list else None
    acf_seasonal = round(float(np.mean(acf_seas_list)), 4) if acf_seas_list else None

    # Actionable deterministic diagnostic flags
    flags: list[str] = []
    if rel_bias > 0.35:
        flags.append("systematic_level_bias")
    if acf_lag1 is not None and abs(acf_lag1) > 0.40:
        flags.append("unmodeled_ar1_autocorrelation")
    if acf_seasonal is not None and abs(acf_seasonal) > 0.30:
        flags.append("unmodeled_seasonality")
    if max_h >= 6 and late_to_early > 1.35:
        flags.append("horizon_error_buildup")
    if len(w_scores) >= 2 and w_cv > 0.25:
        flags.append("high_cross_window_variance")
    if len(w_scores) >= 3 and drift_slope > 0.05 * max(abs(w_mean), 1e-6):
        flags.append("cross_window_drift")

    # Cap per-series payload if many series exist
    if len(per_series) > 20:
        ranked = sorted(per_series.items(), key=lambda kv: kv[1]["score"], reverse=True)
        per_series_out: dict[str, Any] = {
            "total_series": len(per_series),
            "worst_10": dict(ranked[:10]),
            "best_5": dict(ranked[-5:]),
        }
    else:
        per_series_out = per_series

    return {
        "window_stability": {
            "per_window": per_window,
            "mean": round(w_mean, 6),
            "std": round(w_std, 6),
            "cv": round(w_cv, 4),
            "drift_slope": round(drift_slope, 6),
            "worst_window": worst_win,
        },
        "horizon_profile": {
            "horizon": max_h,
            "early_mae": round(early_mae, 5),
            "mid_mae": round(mid_mae, 5),
            "late_mae": round(late_mae, 5),
            "late_to_early_ratio": round(late_to_early, 4),
            "mae_by_step": mae_by_step[:64],
        },
        "residual_anatomy": {
            "mean_bias": round(mean_bias, 6),
            "std": round(resid_std, 6),
            "relative_bias_ratio": round(rel_bias, 4),
            "acf_lag1": acf_lag1,
            "acf_seasonal": acf_seasonal,
            "seasonality_lag": seasonality,
        },
        "per_series": per_series_out,
        "dominant_diagnostic_flags": flags,
    }


def compute_anomaly_diagnostics(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute episode-aware, non-Point-Adjust diagnostics for streaming anomaly detection."""
    y_bin = (np.asarray(y_true, dtype=float) > 0.5).astype(int)
    scores = np.asarray(y_score, dtype=float)
    n = len(y_bin)
    if n == 0:
        return {}

    norm_scores = scores[y_bin == 0]
    anom_scores = scores[y_bin == 1]

    norm_mean = float(np.mean(norm_scores)) if len(norm_scores) else 0.0
    norm_std = float(np.std(norm_scores, ddof=0)) if len(norm_scores) else 1.0
    norm_p95 = float(np.percentile(norm_scores, 95)) if len(norm_scores) else 0.0
    norm_p99 = float(np.percentile(norm_scores, 99)) if len(norm_scores) else 0.0
    anom_mean = float(np.mean(anom_scores)) if len(anom_scores) else 0.0
    sep_ratio = float((anom_mean - norm_mean) / max(norm_std, 1e-9))

    # Extract contiguous ground-truth anomaly episodes
    episodes: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(y_bin):
        if flag == 1 and start is None:
            start = i
        elif flag == 0 and start is not None:
            episodes.append((start, i))
            start = None
    if start is not None:
        episodes.append((start, n))

    # Best point-wise F1 (no point-adjust inflation!) across quantile grid
    best_f1, best_prec, best_rec, best_thr = 0.0, 0.0, 0.0, float(norm_p99)
    if len(anom_scores) > 0 and len(norm_scores) > 0:
        cand = np.unique(np.quantile(scores, np.linspace(0.5, 0.999, 200)))
        for thr in cand:
            pred = scores >= thr
            tp = int(np.sum(pred & (y_bin == 1)))
            fp = int(np.sum(pred & (y_bin == 0)))
            fn = int(np.sum((~pred) & (y_bin == 1)))
            if tp == 0:
                continue
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1 = 2.0 * prec * rec / (prec + rec)
            if f1 > best_f1:
                best_f1, best_prec, best_rec, best_thr = f1, prec, rec, float(thr)

    # Strict 1%-FPR operating threshold on normal stream: evaluate episode recall & early detection delay
    ep_details: list[dict[str, Any]] = []
    delays: list[int] = []
    detected_cnt = 0
    for idx, (s, e) in enumerate(episodes):
        ep_scores = scores[s:e]
        hits = np.where(ep_scores > norm_p99)[0]
        if len(hits) > 0:
            detected_cnt += 1
            delay = int(hits[0])
            delays.append(delay)
        else:
            delay = None
        ep_details.append(
            {
                "episode": idx,
                "span": [int(s), int(e)],
                "length": int(e - s),
                "detected_at_1pct_fpr": delay is not None,
                "detection_delay_steps": delay,
                "peak_score": round(float(np.max(ep_scores)), 4),
            }
        )

    ep_recall = float(detected_cnt / len(episodes)) if episodes else 0.0
    mean_delay = round(float(np.mean(delays)), 2) if delays else None

    flags: list[str] = []
    if sep_ratio < 1.5:
        flags.append("weak_score_separation")
    if episodes and ep_recall < 0.6:
        flags.append("missed_anomaly_episodes")
    if mean_delay is not None and mean_delay > 12.0:
        flags.append("slow_detection_delay")
    if best_f1 < 0.45:
        flags.append("low_point_f1")

    return {
        "score_separation": {
            "normal_mean": round(norm_mean, 5),
            "normal_std": round(norm_std, 5),
            "normal_p95": round(norm_p95, 5),
            "normal_p99": round(norm_p99, 5),
            "anomaly_mean": round(anom_mean, 5),
            "separation_z": round(sep_ratio, 4),
        },
        "pointwise_best": {
            "best_f1": round(best_f1, 4),
            "precision": round(best_prec, 4),
            "recall": round(best_rec, 4),
            "threshold": round(best_thr, 5),
        },
        "episodes_at_1pct_fpr": {
            "num_episodes": len(episodes),
            "detected_episodes": detected_cnt,
            "episode_recall": round(ep_recall, 4),
            "mean_detection_delay_steps": mean_delay,
            "details": ep_details[:20],
        },
        "dominant_diagnostic_flags": flags,
    }
