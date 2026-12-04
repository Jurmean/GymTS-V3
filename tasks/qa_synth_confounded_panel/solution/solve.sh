#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd

sales = pd.read_parquet("/data/sales.parquet")
promos = pd.read_parquet("/data/promos.parquet")
weather = pd.read_parquet("/data/weather.parquet")
meta = pd.read_parquet("/data/store_meta.parquet")

df = (
    sales.merge(promos, on=["store_id", "date", "day_idx"])
    .merge(meta[["store_id", "region"]], on="store_id")
    .merge(weather, on=["date", "day_idx", "region"])
)
df["log_sales"] = np.log(df["sales"].to_numpy(dtype=float))
df["dow_sin"] = np.sin(2 * np.pi * df["day_idx"] / 7.0)
df["dow_cos"] = np.cos(2 * np.pi * df["day_idx"] / 7.0)

h1 = df[df["day_idx"] < 180].copy()
store_ids = sorted(df["store_id"].unique())
store_to_i = {s: i for i, s in enumerate(store_ids)}

def design(sub):
    n = len(sub)
    X = np.zeros((n, len(store_ids) + 4), dtype=float)
    for idx, s in enumerate(sub["store_id"]):
        X[idx, store_to_i[s]] = 1.0
    X[:, len(store_ids)] = sub["is_promo"].to_numpy(dtype=float)
    X[:, len(store_ids) + 1] = sub["weather_index"].to_numpy(dtype=float)
    X[:, len(store_ids) + 2] = sub["dow_sin"].to_numpy(dtype=float)
    X[:, len(store_ids) + 3] = sub["dow_cos"].to_numpy(dtype=float)
    return X

beta, *_ = np.linalg.lstsq(design(h1), h1["log_sales"].to_numpy(dtype=float), rcond=None)
df["resid"] = df["log_sales"].to_numpy(dtype=float) - design(df) @ beta

degraded = []
cp_candidates = []
drops = []
for s, grp in df.groupby("store_id"):
    grp = grp.sort_values("day_idx")
    r = grp["resid"].to_numpy(dtype=float)
    cs = np.cumsum(r - np.mean(r))
    cp = int(np.argmax(cs))
    pre_m = float(np.mean(r[:cp])) if cp > 30 else 0.0
    post_m = float(np.mean(r[cp:])) if cp < len(r) - 30 else 0.0
    shift = post_m - pre_m
    if shift < -0.10 and cp >= 180:
        degraded.append(s)
        cp_candidates.append(cp)
        drops.append((1.0 - np.exp(shift)) * 100.0)

deg_start = int(round(float(np.median(cp_candidates))))
drop_pct = float(np.mean(drops))

best_decoy = None
worst_raw = 999.0
for s, grp in df.groupby("store_id"):
    if s in degraded:
        continue
    m1 = float(grp[grp["day_idx"] < 180]["sales"].mean())
    m2 = float(grp[grp["day_idx"] >= 180]["sales"].mean())
    pct = (m2 - m1) / m1
    if pct < worst_raw:
        worst_raw = pct
        best_decoy = s

out = {
    "answers": {
        "true_degraded_stores": sorted(degraded),
        "degradation_start_day": deg_start,
        "controlled_drop_pct": round(drop_pct, 2),
        "most_confounded_decoy_store": best_decoy,
    },
    "notes": f"Controlled panel DiD found degraded={degraded}, start={deg_start}, drop={drop_pct:.2f}%, decoy={best_decoy}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
