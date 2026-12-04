#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import HuberRegressor

df_a = pd.read_parquet("/data/sensor_a.parquet")
df_b = pd.read_parquet("/data/sensor_b.parquet")

corrupt_mask = df_a["quality_flag"] != "OK"
corrupt_count = int(corrupt_mask.sum())
a_clean = df_a[~corrupt_mask].sort_values("t_sec").drop_duplicates("t_sec")
b_sorted = df_b.sort_values("t_sec")
longest_gap = float(np.max(np.diff(b_sorted["t_sec"].to_numpy(dtype=float))))

ta = a_clean["t_sec"].to_numpy(dtype=float)
va = a_clean["value"].to_numpy(dtype=float)
tb = b_sorted["t_sec"].to_numpy(dtype=float)
vb = b_sorted["value"].to_numpy(dtype=float)

med_b = np.median(vb)
mad_b = np.median(np.abs(vb - med_b)) * 1.4826
inlier_b = np.abs(vb - med_b) < 6.0 * max(mad_b, 1e-6)
tb_in, vb_in = tb[inlier_b], vb[inlier_b]

best_off, best_rho = 0.0, -2.0
for off in np.arange(-180.0, 181.0, 2.0):
    t_aligned = tb_in - off
    m = (t_aligned >= ta[0]) & (t_aligned <= ta[-1])
    if m.sum() < 100:
        continue
    a_interp = np.interp(t_aligned[m], ta, va)
    rho = float(spearmanr(a_interp, vb_in[m]).statistic)
    if rho > best_rho:
        best_rho = rho
        best_off = float(off)

for off in np.arange(best_off - 3.0, best_off + 3.05, 0.25):
    t_aligned = tb_in - off
    m = (t_aligned >= ta[0]) & (t_aligned <= ta[-1])
    a_interp = np.interp(t_aligned[m], ta, va)
    rho = float(spearmanr(a_interp, vb_in[m]).statistic)
    if rho > best_rho:
        best_rho = rho
        best_off = float(off)

t_aligned = tb_in - best_off
m = (t_aligned >= ta[0]) & (t_aligned <= ta[-1])
a_interp = np.interp(t_aligned[m], ta, va)
reg = HuberRegressor().fit(a_interp.reshape(-1, 1), vb_in[m])
gain = float(reg.coef_[0])

out = {
    "answers": {
        "clock_offset_sec": round(best_off, 2),
        "true_gain_ratio": round(gain, 4),
        "corrupted_duplicate_count": corrupt_count,
        "longest_sensor_b_gap_sec": round(longest_gap, 2),
    },
    "notes": f"Aligned offset={best_off:.2f}s (Spearman={best_rho:.4f}), Huber gain={gain:.4f}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
