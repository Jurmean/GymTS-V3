#!/bin/bash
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
