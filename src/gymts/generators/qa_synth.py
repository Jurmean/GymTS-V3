"""Zero-contamination synthetic generator for GymTS-QA (Code-Grounded TS-QA).

Generates 3 complementary benchmark tasks designed so that pure text/visual
eyeballing fails and Python signal processing, statistical testing, feature
extraction, and diagnostic plotting inside the Harbor sandbox are required:

1. qa_synth_signal_structure    - multi-channel FFT, deseasonalized CUSUM, lead-lag, flatline scan
2. qa_synth_leakage_audit       - look-ahead leakage detection, blackout window, variance regime shift
3. qa_synth_anomaly_attribution - multi-entity cascading anomaly onset, affected set, incident interval
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RUNTIME_IMAGE = "gymts-runtime:v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_common_harbor_files(
    task_dir: Path,
    task_id: str,
    description: str,
    difficulty: str,
    tags: list[str],
    instruction: str,
    qa_spec: dict[str, Any],
    provenance: dict[str, Any],
    solve_sh: str,
    agent_timeout_sec: float = 300.0,
) -> None:
    (task_dir / "environment" / "data").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)

    task_toml = f"""schema_version = "1.4"
artifacts = ["/workspace/answer.json", "/workspace/plots"]

[task]
name = "gymts/{task_id}"
description = "{description}"

[metadata]
author_name = "Jurmean"
difficulty = "{difficulty}"
category = "time-series-qa"
tags = {json.dumps(tags)}

[agent]
timeout_sec = {agent_timeout_sec:.1f}

[verifier]
timeout_sec = 60.0
environment_mode = "separate"

[environment]
build_timeout_sec = {agent_timeout_sec:.1f}
cpus = 2
memory_mb = 4096
storage_mb = 4096
gpus = 0
network_mode = "no-network"

[verifier.environment]
network_mode = "no-network"
cpus = 2
memory_mb = 2048
storage_mb = 2048
"""
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")
    (task_dir / "instruction.md").write_text(instruction.strip() + "\n", encoding="utf-8")
    (task_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    env_dockerfile = f"""FROM {RUNTIME_IMAGE}

COPY data/ /data/
RUN chmod -R a-w /data && mkdir -p /workspace/plots && chown -R agent:agent /workspace
WORKDIR /workspace
"""
    (task_dir / "environment" / "Dockerfile").write_text(env_dockerfile, encoding="utf-8")

    verifier_dockerfile = f"""FROM {RUNTIME_IMAGE}
COPY . /tests/
RUN chmod +x /tests/test.sh && chmod -R 700 /tests
WORKDIR /
"""
    (task_dir / "tests" / "Dockerfile").write_text(verifier_dockerfile, encoding="utf-8")

    test_sh = """#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
exec python3 -I -m gymts.verifiers.ts_qa \\
    --answer /workspace/answer.json \\
    --spec /tests/qa_spec.json \\
    --out-dir /logs/verifier
"""
    test_sh_path = task_dir / "tests" / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)

    (task_dir / "tests" / "qa_spec.json").write_text(
        json.dumps(qa_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    solve_path = task_dir / "solution" / "solve.sh"
    solve_path.write_text(solve_sh, encoding="utf-8")
    solve_path.chmod(0o755)


def build_signal_structure_task(out_root: Path, seed: int = 20261201) -> Path:
    task_id = "qa_synth_signal_structure"
    task_dir = out_root / task_id
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n = 4800
    t = np.arange(n, dtype=float)
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=n, freq="1h")

    # 8 channels with distinct properties
    cols: dict[str, np.ndarray] = {}
    for i in range(8):
        # Independent AR(1) innovations + diurnal wave
        eps = rng.normal(0.0, 1.0, size=n)
        ar = np.zeros(n)
        for k in range(1, n):
            ar[k] = 0.65 * ar[k - 1] + eps[k]
        cols[f"ch_{i}"] = 1.5 * np.sin(2 * np.pi * t / 24.0 + i * 0.4) + 0.8 * ar

    # Q1: ch_3 has strong 24h primary + hidden non-harmonic secondary period T2 = 67h
    secondary_period = 67
    cols["ch_3"] = (
        2.8 * np.sin(2 * np.pi * t / 24.0)
        + 1.35 * np.cos(2 * np.pi * t / secondary_period + 0.3)
        + rng.normal(0.0, 0.7, size=n)
    )
    # Inject 4% missing values into ch_3 so naive FFT without interpolation fails
    miss_idx = rng.choice(n, size=int(0.04 * n), replace=False)
    cols["ch_3"][miss_idx] = np.nan

    # Q2: ch_1 has large seasonality (+/-4.0) hiding a clean step mean shift (+1.9) at idx=2815
    changepoint_idx = 2815
    step_signal = np.where(t >= changepoint_idx, 1.9, 0.0)
    cols["ch_1"] = (
        4.0 * np.sin(2 * np.pi * t / 24.0)
        + 1.2 * np.cos(2 * np.pi * t / 168.0)
        + step_signal
        + rng.normal(0.0, 0.55, size=n)
    )

    # Q3: target is strongly driven by ch_5 with exact causal lag = 11 hours
    driver_ch = "ch_5"
    true_lag = 11
    driver_raw = np.zeros(n)
    innov = rng.normal(0.0, 1.4, size=n)
    for k in range(1, n):
        driver_raw[k] = 0.45 * driver_raw[k - 1] + innov[k]
    cols[driver_ch] = driver_raw
    shifted = np.zeros(n)
    shifted[true_lag:] = driver_raw[:-true_lag]
    target = (
        0.85 * shifted
        + 1.8 * np.sin(2 * np.pi * t / 24.0)
        + rng.normal(0.0, 0.65, size=n)
    )

    # Q4: Flatline sensor freezes (>= 24 consecutive identical readings) in ch_2 and ch_6
    flatline_channels = ["ch_2", "ch_6"]
    cols["ch_2"][1120:1158] = cols["ch_2"][1119]
    cols["ch_6"][3410:3446] = cols["ch_6"][3409]

    df = pd.DataFrame({"timestamp": timestamps, "step_idx": np.arange(n, dtype=int), **cols, "target": target})
    parquet_path = data_dir / "series.parquet"
    df.to_parquet(parquet_path, index=False)

    metadata = {
        "schema_version": "1.0",
        "profile": "ts-qa",
        "freq": "1h",
        "num_rows": n,
        "time_col": "timestamp",
        "index_col": "step_idx",
        "channels": [f"ch_{i}" for i in range(8)],
        "target_col": "target",
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    qa_spec = {
        "task_id": task_id,
        "questions": {
            "ch3_secondary_period_hours": {
                "type": "numeric_tolerance",
                "answer": secondary_period,
                "atol": 2.0,
                "decay_scale": 6.0,
                "weight": 0.25,
            },
            "ch1_changepoint_idx": {
                "type": "numeric_tolerance",
                "answer": changepoint_idx,
                "atol": 25.0,
                "decay_scale": 100.0,
                "weight": 0.25,
            },
            "target_driver_channel": {
                "type": "exact",
                "answer": driver_ch,
                "weight": 0.15,
            },
            "target_driver_lag_steps": {
                "type": "numeric_tolerance",
                "answer": true_lag,
                "atol": 0.5,
                "decay_scale": 2.0,
                "weight": 0.15,
            },
            "flatline_channels": {
                "type": "set_f1",
                "answer": flatline_channels,
                "weight": 0.20,
            },
        },
    }

    instruction = """# Time-Series Signal & Regime Diagnostic QA

You are given an 8-channel hourly sensor dataset (`4800` rows) at `/data/series.parquet` along with `/data/metadata.json`.
Use Python analysis (signal processing, statistical tests, and optional diagnostic plots saved to `/workspace/plots/`) to answer all 5 questions below and write your final structured JSON to `/workspace/answer.json`.

## Questions
1. **`ch3_secondary_period_hours`** *(number)*: Channel `ch_3` contains missing values (`NaN`), noise, a dominant 24-hour diurnal cycle, and one hidden non-harmonic secondary periodic component (period between 30 and 150 hours). What is the secondary period in hours?
2. **`ch1_changepoint_idx`** *(integer)*: Channel `ch_1` has strong daily/weekly seasonality hiding a single step mean-shift regime change. At what integer `step_idx` does the regime shift occur?
3. **`target_driver_channel`** *(string)*: Which channel among `ch_0`..`ch_7` is the primary causal lead-lag driver of `target` (for lag $k \\in [1, 48]$ hours, i.e., channel leads target)?
4. **`target_driver_lag_steps`** *(integer)*: By how many hourly steps $k \\in [1, 48]$ does `target_driver_channel` lead `target`?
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
"""

    solve_sh = """#!/bin/bash
set -euo pipefail
python3 - << "PYEOF"
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_parquet("/data/series.parquet")
plots_dir = Path("/workspace/plots")
plots_dir.mkdir(parents=True, exist_ok=True)

# 1. FFT on interpolated ch_3 to find strongest secondary period in [30, 150] hours
s3 = df["ch_3"].interpolate(limit_direction="both").to_numpy(dtype=float)
s3 = s3 - np.mean(s3)
freqs = np.fft.rfftfreq(len(s3), d=1.0)
power = np.abs(np.fft.rfft(s3)) ** 2
periods = np.where(freqs > 0, 1.0 / freqs, np.inf)
mask = (periods >= 30.0) & (periods <= 150.0)
best_idx = np.argmax(power[mask])
sec_period = float(periods[mask][best_idx])

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(periods[mask], power[mask])
ax.axvline(sec_period, color="red", linestyle="--", label=f"T2={sec_period:.1f}h")
ax.set_xlabel("Period (hours)")
ax.set_ylabel("PSD")
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "ch3_psd.png", dpi=100)
plt.close(fig)

# 2. Deseasonalized CUSUM / 168h rolling mean on ch_1 to pinpoint step changepoint
s1 = df["ch_1"].to_numpy(dtype=float)
# Remove exact 24h & 168h harmonic components via rolling 168h moving average difference
t = np.arange(len(s1), dtype=float)
X = np.column_stack([
    np.ones(len(s1)),
    np.sin(2 * np.pi * t / 24.0), np.cos(2 * np.pi * t / 24.0),
    np.sin(2 * np.pi * t / 168.0), np.cos(2 * np.pi * t / 168.0),
])
resid = s1 - X @ np.linalg.lstsq(X, s1, rcond=None)[0]
csum = np.cumsum(resid - np.mean(resid))
# Minimum of cumulative sum corresponds to upward step change
cp_idx = int(np.argmin(csum))

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(pd.Series(resid).rolling(48, center=True).mean())
ax.axvline(cp_idx, color="red", linestyle="--", label=f"CP={cp_idx}")
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "ch1_changepoint.png", dpi=100)
plt.close(fig)

# 3 & 4. Cross-correlation across ch_0..ch_7 for lag k in [1, 48]
y = df["target"].to_numpy(dtype=float)
# Deseasonalize target 24h component
X24 = np.column_stack([np.ones(len(y)), np.sin(2 * np.pi * t / 24.0), np.cos(2 * np.pi * t / 24.0)])
y_res = y - X24 @ np.linalg.lstsq(X24, y, rcond=None)[0]

best_corr = -1.0
best_ch = None
best_lag = None
for i in range(8):
    ch = f"ch_{i}"
    x = df[ch].interpolate(limit_direction="both").to_numpy(dtype=float)
    x_res = x - X24 @ np.linalg.lstsq(X24, x, rcond=None)[0]
    for lag in range(1, 49):
        c = abs(float(np.corrcoef(x_res[:-lag], y_res[lag:])[0, 1]))
        if c > best_corr:
            best_corr = c
            best_ch = ch
            best_lag = lag

# 5. Sensor flatline scan (>= 15 consecutive identical non-NaN readings)
flatlines = []
for i in range(8):
    ch = f"ch_{i}"
    vals = df[ch].to_numpy(dtype=float)
    run_len = 1
    max_run = 1
    for k in range(1, len(vals)):
        if np.isfinite(vals[k]) and np.isfinite(vals[k - 1]) and vals[k] == vals[k - 1]:
            run_len += 1
            if run_len > max_run:
                max_run = run_len
        else:
            run_len = 1
    if max_run >= 15:
        flatlines.append(ch)

out = {
    "answers": {
        "ch3_secondary_period_hours": round(sec_period, 2),
        "ch1_changepoint_idx": cp_idx,
        "target_driver_channel": best_ch,
        "target_driver_lag_steps": best_lag,
        "flatline_channels": sorted(flatlines),
    },
    "notes": f"FFT secondary period={sec_period:.2f}h, CUSUM CP={cp_idx}, driver={best_ch} lag={best_lag} (r={best_corr:.3f}), flatlines={flatlines}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + chr(10), encoding="utf-8")
PYEOF
"""

    provenance = {
        "schema_version": "1.0",
        "source": "synth_regime_diag_v1",
        "seed": seed,
        "rl_train_allowed": False,
        "split": "heldout_test",
        "license": "MIT",
        "files": {"series.parquet": _sha256_file(parquet_path)},
    }

    _write_common_harbor_files(
        task_dir=task_dir,
        task_id=task_id,
        description="Code-grounded multi-channel time-series signal, changepoint, lead-lag, and flatline diagnosis.",
        difficulty="medium",
        tags=["gymts:v1.0", "profile:ts-qa", "tier:rl-fast", "domain:signal-diagnostics"],
        instruction=instruction,
        qa_spec=qa_spec,
        provenance=provenance,
        solve_sh=solve_sh,
    )
    return task_dir


def build_leakage_audit_task(out_root: Path, seed: int = 20261202) -> Path:
    task_id = "qa_synth_leakage_audit"
    task_dir = out_root / task_id
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n = 3600
    t = np.arange(n, dtype=float)
    timestamps = pd.date_range("2026-03-01 00:00:00", periods=n, freq="1h")

    # Target with volatility regime break at t=2100 (std jumps from 0.6 to 2.1 -> ratio ~3.5)
    break_idx = 2100
    pre_std = 0.6
    post_std = 2.1
    innov = np.where(t < break_idx, rng.normal(0.0, pre_std, size=n), rng.normal(0.0, post_std, size=n))
    ar = np.zeros(n)
    for k in range(1, n):
        ar[k] = 0.5 * ar[k - 1] + innov[k]
    target = 10.0 + 2.5 * np.sin(2 * np.pi * t / 24.0) + ar

    # Empirical residual std ratio (post vs pre around break_idx)
    X24 = np.column_stack([np.ones(n), np.sin(2 * np.pi * t / 24.0), np.cos(2 * np.pi * t / 24.0)])
    y_deseas = target - X24 @ np.linalg.lstsq(X24, target, rcond=None)[0]
    true_vol_ratio = float(np.std(y_deseas[break_idx:]) / np.std(y_deseas[:break_idx]))

    # 10 candidate features:
    # - Most are legitimate past/concurrent or noisy features
    # - feat_04 leaks target(t + 6) strongly!
    # - feat_08 leaks target(t + 3) moderately!
    feats: dict[str, np.ndarray] = {}
    for j in range(10):
        name = f"feat_{j:02d}"
        if j in (0, 2, 5):
            # Legitimate lagged features (target(t - lag) + noise)
            lag = j + 1
            arr = np.zeros(n)
            arr[lag:] = 0.65 * y_deseas[:-lag]
            feats[name] = arr + rng.normal(0.0, 0.9, size=n)
        elif j == 4:
            # Strong look-ahead leak k = 6
            lead = 6
            arr = np.zeros(n)
            arr[:-lead] = 0.85 * y_deseas[lead:]
            feats[name] = arr + rng.normal(0.0, 0.55, size=n)
        elif j == 8:
            # Moderate look-ahead leak k = 3
            lead = 3
            arr = np.zeros(n)
            arr[:-lead] = 0.72 * y_deseas[lead:]
            feats[name] = arr + rng.normal(0.0, 0.70, size=n)
        else:
            feats[name] = rng.normal(0.0, 1.0, size=n)

    # Inject a contiguous multi-feature blackout window [1940, 2012] (72 steps)
    burst_start, burst_end = 1940, 2012
    for j in range(10):
        feats[f"feat_{j:02d}"][burst_start:burst_end] = np.nan
    # Also sprinkle small random 1-2h missingness elsewhere
    for j in range(10):
        r_idx = rng.choice(np.r_[0:1900, 2050:n], size=20, replace=False)
        feats[f"feat_{j:02d}"][r_idx] = np.nan

    df = pd.DataFrame({"timestamp": timestamps, "step_idx": np.arange(n, dtype=int), "target": target, **feats})
    parquet_path = data_dir / "dataset.parquet"
    df.to_parquet(parquet_path, index=False)

    metadata = {
        "schema_version": "1.0",
        "profile": "ts-qa",
        "freq": "1h",
        "num_rows": n,
        "feature_cols": [f"feat_{j:02d}" for j in range(10)],
        "target_col": "target",
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    qa_spec = {
        "task_id": task_id,
        "questions": {
            "lookahead_columns": {
                "type": "set_f1",
                "answer": ["feat_04", "feat_08"],
                "weight": 0.35,
            },
            "strongest_leak_lead_steps": {
                "type": "numeric_tolerance",
                "answer": 6,
                "atol": 0.5,
                "decay_scale": 2.0,
                "weight": 0.20,
            },
            "missing_burst_interval": {
                "type": "interval_iou",
                "answer": [burst_start, burst_end],
                "weight": 0.25,
            },
            "volatility_ratio_post_vs_pre": {
                "type": "numeric_tolerance",
                "answer": round(true_vol_ratio, 3),
                "atol": 0.35,
                "decay_scale": 1.0,
                "weight": 0.20,
            },
        },
    }

    instruction = """# Time-Series Data Quality & Look-Ahead Leakage Audit QA

Before building a forecasting model on `/data/dataset.parquet` (`3600` hourly rows, `target` + `feat_00`..`feat_09`), perform a rigorous Python audit (you may save diagnostic plots to `/workspace/plots/`) and write your findings to `/workspace/answer.json`.

## Questions
1. **`lookahead_columns`** *(list of strings)*: Some features are legitimate lagged predictors (correlating most strongly with past `target(t - k)`), while others secretly suffer from **future look-ahead leakage** (peaking sharply at positive future lead `corr(feat[t], target[t + k])` for $k \\in [1, 24]$). Identify all look-ahead leaking feature columns.
2. **`strongest_leak_lead_steps`** *(integer)*: For the strongest look-ahead leaking feature, by how many forward steps $k \\ge 1$ does it peek into future `target(t + k)`?
3. **`missing_burst_interval`** *(`[start_idx, end_idx]`)*: Find the `[start_idx, end_idx]` (half-open step indices) of the longest contiguous blackout interval where **all 10 features** are simultaneously `NaN`.
4. **`volatility_ratio_post_vs_pre`** *(float)*: After removing the 24-hour diurnal cycle from `target`, `target` undergoes a single volatility regime shift in the second half of the series. Compute the ratio $\\sigma_{\\text{post}} / \\sigma_{\\text{pre}}$ of the deseasonalized target standard deviation after vs. before the regime shift.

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
"""

    solve_sh = """#!/bin/bash
set -euo pipefail
python3 - << "PYEOF"
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_parquet("/data/dataset.parquet")
plots_dir = Path("/workspace/plots")
plots_dir.mkdir(parents=True, exist_ok=True)

n = len(df)
t = np.arange(n, dtype=float)
y = df["target"].to_numpy(dtype=float)
X24 = np.column_stack([np.ones(n), np.sin(2 * np.pi * t / 24.0), np.cos(2 * np.pi * t / 24.0)])
y_res = y - X24 @ np.linalg.lstsq(X24, y, rcond=None)[0]

# 1 & 2. Asymmetric lead-lag correlation scan (-24..+24)
# Positive k means corr(feat[t], target[t + k]) -> look-ahead leak!
leakers = []
strongest_r = -1.0
strongest_k = 0
fig, ax = plt.subplots(figsize=(9, 4))
for j in range(10):
    col = f"feat_{j:02d}"
    x = df[col].to_numpy(dtype=float)
    ks = list(range(-24, 25))
    corrs = []
    for k in ks:
        if k > 0:
            a, b = x[:-k], y_res[k:]
        elif k < 0:
            a, b = x[-k:], y_res[:k]
        else:
            a, b = x, y_res
        valid = np.isfinite(a) & np.isfinite(b)
        corrs.append(abs(float(np.corrcoef(a[valid], b[valid])[0, 1])))
    corrs_arr = np.array(corrs)
    best_pos = int(np.argmax(corrs_arr))
    best_k = ks[best_pos]
    best_r = float(corrs_arr[best_pos])
    if best_k > 0 and best_r > 0.35:
        leakers.append(col)
        ax.plot(ks, corrs_arr, label=f"{col} (k=+{best_k}, r={best_r:.2f})")
        if best_r > strongest_r:
            strongest_r = best_r
            strongest_k = best_k
ax.axvline(0, color="black", linestyle=":")
ax.set_xlabel("k (positive = feat[t] correlates with future target[t+k])")
ax.set_ylabel("|corr|")
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "leakage_lead_lag.png", dpi=100)
plt.close(fig)

# 3. Longest contiguous blackout where all 10 features are NaN
feat_cols = [f"feat_{j:02d}" for j in range(10)]
all_nan = df[feat_cols].isna().all(axis=1).to_numpy()
best_len = 0
best_span = [0, 1]
cur_start = None
for idx, flag in enumerate(all_nan):
    if flag and cur_start is None:
        cur_start = idx
    elif not flag and cur_start is not None:
        if idx - cur_start > best_len:
            best_len = idx - cur_start
            best_span = [cur_start, idx]
        cur_start = None
if cur_start is not None and n - cur_start > best_len:
    best_span = [cur_start, n]

# 4. Volatility regime break detection via rolling variance CUSUM
sq = y_res ** 2
csum = np.cumsum(sq - np.mean(sq))
vol_break = int(np.argmin(csum))
vol_ratio = float(np.std(y_res[vol_break:]) / np.std(y_res[:vol_break]))

out = {
    "answers": {
        "lookahead_columns": sorted(leakers),
        "strongest_leak_lead_steps": strongest_k,
        "missing_burst_interval": best_span,
        "volatility_ratio_post_vs_pre": round(vol_ratio, 3),
    },
    "notes": f"Leakers={leakers}, strongest lead=+{strongest_k}, blackout={best_span}, vol_break={vol_break}, ratio={vol_ratio:.3f}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + chr(10), encoding="utf-8")
PYEOF
"""

    provenance = {
        "schema_version": "1.0",
        "source": "synth_leakage_audit_v1",
        "seed": seed,
        "rl_train_allowed": False,
        "split": "heldout_test",
        "license": "MIT",
        "files": {"dataset.parquet": _sha256_file(parquet_path)},
    }

    _write_common_harbor_files(
        task_dir=task_dir,
        task_id=task_id,
        description="Data-quality and future look-ahead leakage audit QA on multivariate time series.",
        difficulty="medium",
        tags=["gymts:v1.0", "profile:ts-qa", "tier:rl-fast", "domain:leakage-audit"],
        instruction=instruction,
        qa_spec=qa_spec,
        provenance=provenance,
        solve_sh=solve_sh,
    )
    return task_dir


def build_anomaly_attribution_task(out_root: Path, seed: int = 20261203) -> Path:
    task_id = "qa_synth_anomaly_attribution"
    task_dir = out_root / task_id
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n = 2000
    t = np.arange(n, dtype=float)
    timestamps = pd.date_range("2026-05-10 00:00:00", periods=n, freq="1min")

    services = [
        "svc_api_gateway",
        "svc_auth",
        "svc_catalog",
        "svc_search",
        "svc_cart",
        "svc_order",
        "svc_checkout",
        "svc_payment",
        "svc_inventory",
        "svc_db_shard_1",
        "svc_db_shard_2",
        "svc_batch_etl",
    ]
    root_svc = "svc_db_shard_2"
    cascade = {
        "svc_db_shard_2": (0, 8.5),    # earliest onset, strongest anomaly
        "svc_order": (5, 6.2),
        "svc_checkout": (9, 5.5),
        "svc_api_gateway": (13, 4.8),
    }
    inc_start, inc_end = 1320, 1485

    rows = []
    root_peak_z = 0.0
    for idx, svc in enumerate(services):
        base_lat = 25.0 + 5.0 * (idx % 4) + 3.0 * np.sin(2 * np.pi * t / 360.0 + idx * 0.2)
        lat_noise = rng.normal(0.0, 2.0, size=n)
        latency = base_lat + lat_noise
        err_rate = np.clip(rng.normal(0.004, 0.0015, size=n), 0.0, 1.0)
        cpu = np.clip(35.0 + 8.0 * np.sin(2 * np.pi * t / 360.0) + rng.normal(0.0, 2.5, size=n), 5.0, 100.0)

        # Decoy scheduled CPU job on svc_batch_etl (no latency/error incident!)
        if svc == "svc_batch_etl":
            cpu[880:915] += 28.0

        if svc in cascade:
            delay, severity = cascade[svc]
            s0 = inc_start + delay
            s1 = inc_end
            # Smooth bell-topped anomaly plateau
            span = np.arange(s1 - s0, dtype=float)
            envelope = np.clip(np.sin(np.pi * span / max(len(span), 1)) * 1.4, 0.4, 1.0)
            pre_mean = float(np.mean(latency[:inc_start]))
            pre_std = float(np.std(latency[:inc_start]))
            latency[s0:s1] += severity * pre_std * envelope
            err_rate[s0:s1] = np.clip(err_rate[s0:s1] + 0.06 * envelope, 0.0, 1.0)
            if svc == root_svc:
                z_series = (latency - pre_mean) / pre_std
                root_peak_z = float(np.max(z_series[s0:s1]))

        rows.append(
            pd.DataFrame(
                {
                    "series_id": svc,
                    "timestamp": timestamps,
                    "step_idx": np.arange(n, dtype=int),
                    "latency_ms": latency,
                    "error_rate": err_rate,
                    "cpu_pct": cpu,
                }
            )
        )

    df = pd.concat(rows, ignore_index=True)
    parquet_path = data_dir / "metrics.parquet"
    df.to_parquet(parquet_path, index=False)

    metadata = {
        "schema_version": "1.0",
        "profile": "ts-qa",
        "freq": "1min",
        "num_entities": len(services),
        "steps_per_entity": n,
        "entities": services,
        "metric_cols": ["latency_ms", "error_rate", "cpu_pct"],
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    qa_spec = {
        "task_id": task_id,
        "questions": {
            "root_entity": {
                "type": "exact",
                "answer": root_svc,
                "weight": 0.35,
            },
            "affected_entities": {
                "type": "set_f1",
                "answer": sorted(cascade.keys()),
                "weight": 0.25,
            },
            "incident_interval": {
                "type": "interval_iou",
                "answer": [inc_start, inc_end],
                "weight": 0.25,
            },
            "root_peak_latency_zscore": {
                "type": "numeric_tolerance",
                "answer": round(root_peak_z, 2),
                "atol": 1.2,
                "decay_scale": 3.0,
                "weight": 0.15,
            },
        },
    }

    instruction = """# Multi-Entity Cascading Anomaly Attribution QA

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
"""

    solve_sh = """#!/bin/bash
set -euo pipefail
python3 - << "PYEOF"
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_parquet("/data/metrics.parquet")
plots_dir = Path("/workspace/plots")
plots_dir.mkdir(parents=True, exist_ok=True)

affected = {}
z_map = {}
for svc, grp in df.groupby("series_id", sort=True):
    grp = grp.sort_values("step_idx")
    lat = grp["latency_ms"].to_numpy(dtype=float)
    err = grp["error_rate"].to_numpy(dtype=float)
    # Robust baseline from first 1000 steps (or median/MAD)
    lat_med = float(np.median(lat))
    lat_std = float(np.std(lat[lat < np.percentile(lat, 85)]))
    err_med = float(np.median(err))
    err_std = float(np.std(err[err < np.percentile(err, 85)]))

    z_lat = (lat - lat_med) / max(lat_std, 1e-6)
    z_err = (err - err_med) / max(err_std, 1e-6)
    z_map[svc] = z_lat

    anom = (z_lat > 3.5) & (z_err > 3.5)
    # Require sustained anomaly (>= 20 steps)
    roll = pd.Series(anom.astype(int)).rolling(10, min_periods=10).sum().to_numpy()
    hits = np.where(roll >= 8)[0]
    if len(hits) >= 20:
        onset = int(hits[0] - 9)
        end = int(hits[-1] + 1)
        # Recompute z against strict pre-onset baseline
        pre_mean = float(np.mean(lat[:onset]))
        pre_std = float(np.std(lat[:onset]))
        peak_z = float(np.max((lat[onset:end] - pre_mean) / max(pre_std, 1e-6)))
        affected[svc] = {"onset": onset, "end": end, "peak_z": peak_z}

root_svc = min(affected, key=lambda s: affected[s]["onset"])
root_info = affected[root_svc]

fig, ax = plt.subplots(figsize=(9, 4))
for svc in sorted(affected):
    svc_onset = affected[svc]["onset"]
    ax.plot(z_map[svc], label=f"{svc} (onset={svc_onset})")
ax.set_xlim(max(0, root_info["onset"] - 100), min(2000, root_info["end"] + 100))
ax.set_xlabel("step_idx")
ax.set_ylabel("latency z-score")
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "incident_cascade.png", dpi=100)
plt.close(fig)

out = {
    "answers": {
        "root_entity": root_svc,
        "affected_entities": sorted(affected.keys()),
        "incident_interval": [root_info["onset"], root_info["end"]],
        "root_peak_latency_zscore": round(root_info["peak_z"], 2),
    },
    "notes": f"Root={root_svc}, affected={sorted(affected.keys())}, onset={root_info.get(chr(111)+chr(110)+chr(115)+chr(101)+chr(116))}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + chr(10), encoding="utf-8")
PYEOF
"""

    provenance = {
        "schema_version": "1.0",
        "source": "synth_microservice_rca_v1",
        "seed": seed,
        "rl_train_allowed": False,
        "split": "heldout_test",
        "license": "MIT",
        "files": {"metrics.parquet": _sha256_file(parquet_path)},
    }

    _write_common_harbor_files(
        task_dir=task_dir,
        task_id=task_id,
        description="Multi-entity cascading latency/error anomaly attribution QA on microservice telemetry.",
        difficulty="medium",
        tags=["gymts:v1.0", "profile:ts-qa", "tier:rl-fast", "domain:rca-attribution"],
        instruction=instruction,
        qa_spec=qa_spec,
        provenance=provenance,
        solve_sh=solve_sh,
    )
    return task_dir


def generate_qa_demo_suite(out_root: Path) -> list[Path]:
    return [
        build_signal_structure_task(out_root),
        build_leakage_audit_task(out_root),
        build_anomaly_attribution_task(out_root),
    ]
