#!/bin/bash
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
