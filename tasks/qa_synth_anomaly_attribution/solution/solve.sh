#!/bin/bash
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
