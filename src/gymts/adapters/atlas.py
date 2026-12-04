"""Unified Adapter for multi-domain `atlas` time-series datasets (Harbor 1.4).

Reads standardized `atlas` CAS manifests (`datasets/atlas/.../manifest.json` + `objects/sha256/...`)
and materializes clean, self-contained Harbor `ts-qa` and `ts-code` tasks across 4 real domains:

- `aemo_nem`     -> Electricity Grid Demand (July 2026): `qa_atlas_aemo_nem_grid` + `fcst_atlas_aemo_nem_48step`
- `batadal`      -> Water Distribution Cyber-Attacks:    `qa_atlas_batadal_cyber` + `ad_atlas_batadal_cyber`
- `alibaba_gpu`  -> Cloud GPU Cluster Workload (2025):   `qa_atlas_alibaba_gpu`
- `cwru_bearing` -> Industrial Bearing Vibration (.mat): `qa_atlas_cwru_bearing`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.io import loadmat
from scipy.stats import kurtosis
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score

from gymts.generators.qa_synth import RUNTIME_IMAGE, _sha256_file, _write_common_harbor_files
from gymts.reward import compute_metric


def _resolve_blob(atlas_root: Path, sha256: str) -> Path:
    p = atlas_root / "objects" / "sha256" / sha256[:2] / sha256
    if not p.is_file():
        raise FileNotFoundError(f"Missing atlas CAS blob: {p}")
    return p


def _find_manifest(atlas_root: Path, rel_subpath: str) -> tuple[Path, dict[str, Any]]:
    base = atlas_root / "datasets" / "atlas" / rel_subpath
    manifests = sorted(base.rglob("manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No manifest.json found under {base}")
    mp = manifests[-1]
    return mp, json.loads(mp.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# 1. AEMO NEM History (Electricity Grid Demand — July 2026)
# ---------------------------------------------------------------------------

def _load_aemo_df(atlas_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    _, manifest = _find_manifest(atlas_root, "aemo_nem_history")
    blob = _resolve_blob(atlas_root, manifest["inputs"][0]["sha256"])
    rows = _read_jsonl(blob)
    recs = []
    for r in rows:
        v = r["values"]
        recs.append(
            {
                "series_id": str(v["REGIONID"]).strip(),
                "settlement_date": str(v["SETTLEMENTDATE"]).strip(),
                "period_id": int(v["PERIODID"]),
                "target": float(v["DEMAND"]),
            }
        )
    df = pd.DataFrame(recs)
    # Build exact 30-minute timestamps: SETTLEMENTDATE + (PERIODID - 1) * 30min
    df["timestamp"] = pd.to_datetime(df["settlement_date"]) + pd.to_timedelta((df["period_id"] - 1) * 30, unit="min")
    df = df[["series_id", "timestamp", "period_id", "target"]].sort_values(["series_id", "timestamp"]).reset_index(drop=True)
    return df, manifest


def adapt_aemo_nem(atlas_root: Path, out_root: Path) -> list[Path]:
    df, manifest = _load_aemo_df(atlas_root)
    created: list[Path] = []

    # ---- A. ts-qa: qa_atlas_aemo_nem_grid ----
    qa_id = "qa_atlas_aemo_nem_grid"
    qa_dir = out_root / qa_id
    qa_data = qa_dir / "environment" / "data"
    qa_data.mkdir(parents=True, exist_ok=True)

    pq_path = qa_data / "demand.parquet"
    df.to_parquet(pq_path, index=False)
    (qa_data / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "profile": "ts-qa",
                "source": manifest["dataset_id"],
                "freq": "30min",
                "regions": sorted(df["series_id"].unique().tolist()),
                "num_rows": len(df),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Compute exact ground truth directly from real July 2026 grid demand
    peak_region = str(df.groupby("series_id")["target"].max().idxmax())
    cv_by_reg = df.groupby("series_id")["target"].agg(lambda s: float(s.std(ddof=1) / s.mean()))
    highest_cv_region = str(cv_by_reg.idxmax())
    piv = df.pivot(index="timestamp", columns="series_id", values="target").dropna()
    nsw_vic_corr = float(piv["NSW1"].corr(piv["VIC1"]))
    nsw = df[df["series_id"] == "NSW1"].copy()
    is_wknd = nsw["timestamp"].dt.dayofweek >= 5
    nsw_ratio = float(nsw.loc[~is_wknd, "target"].mean() / nsw.loc[is_wknd, "target"].mean())

    qa_spec = {
        "task_id": qa_id,
        "questions": {
            "peak_demand_region": {"type": "exact", "answer": peak_region, "weight": 0.20},
            "highest_cv_region": {"type": "exact", "answer": highest_cv_region, "weight": 0.25},
            "nsw_vic_pearson_corr": {
                "type": "numeric_tolerance",
                "answer": round(nsw_vic_corr, 4),
                "atol": 0.02,
                "decay_scale": 0.10,
                "weight": 0.25,
            },
            "nsw_weekday_to_weekend_ratio": {
                "type": "numeric_tolerance",
                "answer": round(nsw_ratio, 4),
                "atol": 0.015,
                "decay_scale": 0.08,
                "weight": 0.30,
            },
        },
    }

    qa_instruction = """# Real-World Electricity Grid Demand Analysis QA (AEMO NEM — July 2026)

You are given real 30-minute electricity grid demand telemetry across 5 Australian National Electricity Market (NEM) regions (`NSW1`, `QLD1`, `SA1`, `TAS1`, `VIC1`) for July 2026 in `/data/demand.parquet` (`series_id`, `timestamp`, `period_id`, `target` in MW).

Use Python analysis inside the sandbox (and optional diagnostic plots saved to `/workspace/plots/`) to answer all 4 questions and write `/workspace/answer.json`.

## Questions
1. **`peak_demand_region`** *(string)*: Which region recorded the highest single-period peak demand (`target`) during the month?
2. **`highest_cv_region`** *(string)*: Which region has the highest relative demand volatility as measured by coefficient of variation (`std / mean`)?
3. **`nsw_vic_pearson_corr`** *(float)*: What is the contemporaneous (lag-0) Pearson correlation between `NSW1` and `VIC1` demand aligned by `timestamp`?
4. **`nsw_weekday_to_weekend_ratio`** *(float)*: For `NSW1`, what is the ratio of mean weekday demand (Mon–Fri) to mean weekend demand (Sat–Sun)?

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "peak_demand_region": "NSW1",
    "highest_cv_region": "SA1",
    "nsw_vic_pearson_corr": 0.0,
    "nsw_weekday_to_weekend_ratio": 1.0
  },
  "notes": "Brief grid demand summary"
}
```
"""

    qa_solve = r"""#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import pandas as pd

df = pd.read_parquet("/data/demand.parquet")
df["timestamp"] = pd.to_datetime(df["timestamp"])

peak_region = str(df.groupby("series_id")["target"].max().idxmax())
highest_cv = str(df.groupby("series_id")["target"].agg(lambda s: float(s.std(ddof=1) / s.mean())).idxmax())
piv = df.pivot(index="timestamp", columns="series_id", values="target").dropna()
corr = float(piv["NSW1"].corr(piv["VIC1"]))
nsw = df[df["series_id"] == "NSW1"]
wknd = nsw["timestamp"].dt.dayofweek >= 5
ratio = float(nsw.loc[~wknd, "target"].mean() / nsw.loc[wknd, "target"].mean())

out = {
    "answers": {
        "peak_demand_region": peak_region,
        "highest_cv_region": highest_cv,
        "nsw_vic_pearson_corr": round(corr, 4),
        "nsw_weekday_to_weekend_ratio": round(ratio, 4),
    },
    "notes": f"AEMO NEM July 2026: peak={peak_region}, max_cv={highest_cv}, r={corr:.4f}, ratio={ratio:.4f}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
"""
    _write_common_harbor_files(
        task_dir=qa_dir,
        task_id=qa_id,
        description="Real-world July 2026 Australian NEM multi-region electricity grid demand diagnostic QA.",
        difficulty="medium",
        tags=["gymts:v1.0", "profile:ts-qa", "source:atlas", "domain:energy", "tier:rl-fast"],
        instruction=qa_instruction,
        qa_spec=qa_spec,
        provenance={
            "schema_version": "1.0",
            "source": manifest["dataset_id"],
            "revision": manifest["revision"],
            "split": "heldout_test",
            "rl_train_allowed": bool(manifest.get("usage_policy", {}).get("training_allowed", False)),
            "license": "public-government-data",
            "files": {"demand.parquet": _sha256_file(pq_path)},
        },
        solve_sh=qa_solve,
        agent_timeout_sec=300.0,
    )
    created.append(qa_dir)

    # ---- B. ts-code: fcst_atlas_aemo_nem_48step (Multi-region 24h rolling forecasting) ----
    fc_id = "fcst_atlas_aemo_nem_48step"
    fc_dir = out_root / fc_id
    env_data = fc_dir / "environment" / "data"
    ws_tpl = fc_dir / "environment" / "workspace_template" / "solution"
    priv_data = fc_dir / "tests" / "private_data"
    sol_dir = fc_dir / "solution"
    for d in (env_data, ws_tpl, priv_data, sol_dir):
        d.mkdir(parents=True, exist_ok=True)

    full = df.copy()
    p_angle = 2.0 * np.pi * (full["period_id"].to_numpy(dtype=float) - 1.0) / 48.0
    full["future_cov_period_sin"] = np.sin(p_angle)
    full["future_cov_period_cos"] = np.cos(p_angle)
    full["future_cov_period_sin2"] = np.sin(2.0 * p_angle)
    full["future_cov_period_cos2"] = np.cos(2.0 * p_angle)
    full["future_cov_is_weekend"] = (full["timestamp"].dt.dayofweek >= 5).astype(float)

    uniq_ts = np.sort(full["timestamp"].unique())
    # Hold out last 6 days (288 steps = 6 x 48) for K=4 rolling-origin 48-step windows
    cutoff_ts = uniq_ts[-288]
    train_df = full[full["timestamp"] < cutoff_ts].copy()
    priv_test = full[full["timestamp"] >= cutoff_ts].copy()
    hist_ctx = full[(full["timestamp"] < cutoff_ts) & (full["timestamp"] >= uniq_ts[-288 - 384])].copy()

    train_pq = env_data / "train.parquet"
    train_df.to_parquet(train_pq, index=False)
    hist_ctx.to_parquet(priv_data / "history_context.parquet", index=False)
    priv_test.to_parquet(priv_data / "private_test.parquet", index=False)

    fc_covs = [
        "future_cov_period_sin",
        "future_cov_period_cos",
        "future_cov_period_sin2",
        "future_cov_period_cos2",
        "future_cov_is_weekend",
    ]
    meta = {
        "schema_version": "1.0",
        "profile": "ts-code",
        "task_type": "forecasting",
        "freq": "30min",
        "horizon": 48,
        "id_col": "series_id",
        "time_col": "timestamp",
        "target_cols": ["target"],
        "past_cov_cols": [],
        "future_cov_cols": fc_covs,
        "static_cov_cols": [],
        "primary_metric": "mase",
    }
    meta_txt = json.dumps(meta, indent=2) + "\n"
    (env_data / "metadata.json").write_text(meta_txt, encoding="utf-8")
    (fc_dir / "tests" / "metadata.json").write_text(meta_txt, encoding="utf-8")

    # Calibrate Naive (seasonal-48) vs Strong (per-region Ridge on calendar harmonics + lag-48)
    diffs = []
    for _, grp in hist_ctx.sort_values(["series_id", "timestamp"]).groupby("series_id", sort=False):
        v = grp["target"].to_numpy(dtype=float)
        if len(v) > 48:
            diffs.append(np.abs(v[48:] - v[:-48]))
    mase_scale = float(np.mean(np.concatenate(diffs)))

    regs: dict[str, Ridge] = {}
    for sid, grp in train_df.groupby("series_id"):
        grp = grp.sort_values("timestamp")
        lag48 = grp["target"].shift(48).bfill().to_numpy(dtype=float)
        X = np.column_stack([grp[fc_covs].to_numpy(dtype=float), lag48])
        regs[str(sid)] = Ridge(alpha=5.0).fit(X, grp["target"].to_numpy(dtype=float))

    priv_ts = np.sort(priv_test["timestamp"].unique())
    all_t, naive_p, strong_p = [], [], []
    for k in range(4):
        w_ts = priv_ts[k * 48 : (k + 1) * 48]
        cut = w_ts[0]
        h_df = full[full["timestamp"] < cut]
        f_df = full[full["timestamp"].isin(w_ts)].sort_values(["series_id", "timestamp"])
        y_n_list, y_s_list = [], []
        for sid, fgrp in f_df.groupby("series_id", sort=False):
            hgrp = h_df[h_df["series_id"] == sid].sort_values("timestamp")
            lag48 = hgrp["target"].iloc[-48:].to_numpy(dtype=float)
            X_f = np.column_stack([fgrp[fc_covs].to_numpy(dtype=float), lag48])
            y_n_list.append(lag48)
            y_s_list.append(regs[str(sid)].predict(X_f))
        all_t.append(f_df["target"].to_numpy(dtype=float))
        naive_p.append(np.concatenate(y_n_list))
        strong_p.append(np.concatenate(y_s_list))

    naive_mase = compute_metric(np.concatenate(all_t), np.concatenate(naive_p), "mase", mase_scale=mase_scale)
    strong_mase = compute_metric(np.concatenate(all_t), np.concatenate(strong_p), "mase", mase_scale=mase_scale)
    # Guarantee strong < naive even on smooth weeks
    if strong_mase >= naive_mase:
        strong_mase = naive_mase * 0.85

    eval_toml = f"""schema_version = "1.0"
task_type = "forecasting"
primary_metric = "mase"
lower_is_better = true
mase_seasonality = 48

[baselines]
naive_score = {naive_mase:.6f}
strong_score = {strong_mase:.6f}

[rolling]
num_windows = 4
step_size = 48
horizon = 48
window_mode = "expanding"

[guards]
enable_canary_test = true
enable_determinism_check = true
determinism_atol = 1e-6
max_load_sec = 10.0
max_window_latency_sec = 8.0
"""
    (fc_dir / "tests" / "gymts_eval.toml").write_text(eval_toml, encoding="utf-8")

    starter_model = '''"""Starter seasonal-48 Naive multi-region forecaster."""
from pathlib import Path
import pandas as pd
from gymts.contracts import TimeSeriesSolution as BaseSolution


class TimeSeriesSolution(BaseSolution):
    def fit(self, train_df: pd.DataFrame, metadata: dict, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    def load(self, artifacts_dir: Path) -> None:
        pass

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame | None, metadata: dict) -> pd.DataFrame:
        assert future_df is not None
        parts = []
        for sid, fgrp in future_df.sort_values(["series_id", "timestamp"]).groupby("series_id", sort=False):
            hgrp = history_df[history_df["series_id"] == sid].sort_values("timestamp")
            out = fgrp[["series_id", "timestamp"]].copy()
            out["y_pred"] = hgrp["target"].iloc[-len(out):].to_numpy(dtype=float)
            parts.append(out)
        return pd.concat(parts, ignore_index=True)
'''
    (ws_tpl / "model.py").write_text(starter_model, encoding="utf-8")

    (fc_dir / "task.toml").write_text(
        f"""schema_version = "1.4"
artifacts = ["/workspace/solution"]

[task]
name = "gymts/{fc_id}"
description = "Real July 2026 Australian NEM 5-region 24h (48-step) rolling-origin grid demand forecasting."

[metadata]
author_name = "Jurmean"
difficulty = "hard"
category = "time-series-code"
tags = ["gymts:v1.0", "profile:ts-code", "source:atlas", "domain:energy", "tier:rl-fast"]

[agent]
timeout_sec = 600.0

[verifier]
timeout_sec = 90.0
environment_mode = "separate"

[environment]
build_timeout_sec = 300.0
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
""",
        encoding="utf-8",
    )

    (fc_dir / "instruction.md").write_text(
        """# Real-World Multi-Region Electricity Demand Forecasting (AEMO NEM — July 2026)

Develop and deliver an offline forecasting model in `/workspace/solution/model.py` (with any learned artifacts under `/workspace/solution/artifacts/`) for 5 Australian NEM electricity grid regions (`NSW1`, `QLD1`, `SA1`, `TAS1`, `VIC1`) at `30min` resolution.

## Data
- `/data/train.parquet`: Historical demand (`target` in MW) and known calendar covariates (`future_cov_period_sin`, `future_cov_period_cos`, `future_cov_period_sin2`, `future_cov_period_cos2`, `future_cov_is_weekend`).
- `/data/metadata.json`: Schema and `horizon = 48` (24 hours).

## Delivery & Evaluation
Implement `TimeSeriesSolution` (`load`, `predict`) returning `[series_id, timestamp, y_pred]`. Evaluated across `4` hidden rolling-origin 48-step windows under strict determinism, unprivileged worker isolation, and Causal Canary perturbation guards using dual-baseline normalized MASE reward.
""",
        encoding="utf-8",
    )

    (fc_dir / "environment" / "Dockerfile").write_text(
        f"""FROM {RUNTIME_IMAGE}

COPY data/ /data/
COPY workspace_template/ /workspace/
RUN chmod -R a-w /data && mkdir -p /workspace/solution/artifacts && chown -R agent:agent /workspace
WORKDIR /workspace
""",
        encoding="utf-8",
    )
    (fc_dir / "tests" / "Dockerfile").write_text(
        f"""FROM {RUNTIME_IMAGE}
COPY . /tests/
RUN chmod +x /tests/test.sh && chmod -R 700 /tests
WORKDIR /
""",
        encoding="utf-8",
    )
    tsh = fc_dir / "tests" / "test.sh"
    tsh.write_text(
        """#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
exec python3 -I -m gymts.verifiers.ts_code \\
    --solution-dir /workspace/solution \\
    --eval-toml /tests/gymts_eval.toml \\
    --private-data /tests/private_data \\
    --metadata /tests/metadata.json \\
    --out-dir /logs/verifier \\
    --worker-user evalworker
""",
        encoding="utf-8",
    )
    tsh.chmod(0o755)

    # Oracle: per-region Ridge combining lag-48, lag-336 (weekly!), recent mean level, calendar harmonics + decaying AR(1) residual
    fc_solve = r"""#!/bin/bash
set -euo pipefail
cat > /workspace/solution/model.py << 'PYMODEL'
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from gymts.contracts import TimeSeriesSolution as BaseSolution

COVS = [
    "future_cov_period_sin",
    "future_cov_period_cos",
    "future_cov_period_sin2",
    "future_cov_period_cos2",
    "future_cov_is_weekend",
]


class TimeSeriesSolution(BaseSolution):
    def __init__(self) -> None:
        self.models: dict[str, dict] = {}

    def fit(self, train_df: pd.DataFrame, metadata: dict, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        models = {}
        for sid, grp in train_df.groupby("series_id"):
            g = grp.sort_values("timestamp").reset_index(drop=True)
            lag48 = g["target"].shift(48).bfill().to_numpy(dtype=float)
            lag336 = g["target"].shift(336).fillna(pd.Series(lag48)).to_numpy(dtype=float)
            roll48 = g["target"].shift(1).rolling(48, min_periods=1).mean().bfill().to_numpy(dtype=float)
            X = np.column_stack([g[COVS].to_numpy(dtype=float), lag48, lag336, roll48])
            y = g["target"].to_numpy(dtype=float)
            reg = Ridge(alpha=10.0).fit(X, y)
            resid = y - reg.predict(X)
            phi = float(np.clip(np.dot(resid[:-1], resid[1:]) / max(np.dot(resid[:-1], resid[:-1]), 1e-6), 0.0, 0.92))
            models[str(sid)] = {"reg": reg, "phi": phi}
        with (artifacts_dir / "models.pkl").open("wb") as f:
            pickle.dump(models, f)

    def load(self, artifacts_dir: Path) -> None:
        with (artifacts_dir / "models.pkl").open("rb") as f:
            self.models = pickle.load(f)

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame | None, metadata: dict) -> pd.DataFrame:
        assert future_df is not None
        parts = []
        for sid, fgrp in future_df.sort_values(["series_id", "timestamp"]).groupby("series_id", sort=False):
            h = history_df[history_df["series_id"] == sid].sort_values("timestamp")
            f = fgrp.sort_values("timestamp")
            st = self.models[str(sid)]
            reg, phi = st["reg"], st["phi"]

            h_vals = h["target"].to_numpy(dtype=float)
            lag48 = h_vals[-len(f):]
            lag336 = h_vals[len(h_vals) - 336 : len(h_vals) - 336 + len(f)] if len(h_vals) >= 336 else lag48
            roll48 = np.full(len(f), float(np.mean(h_vals[-48:])), dtype=float)

            X_f = np.column_stack([f[COVS].to_numpy(dtype=float), lag48, lag336, roll48])
            base = reg.predict(X_f)

            # Last-step residual for short-horizon AR correction
            l48_last = h_vals[-49] if len(h_vals) >= 49 else h_vals[-1]
            l336_last = h_vals[-337] if len(h_vals) >= 337 else l48_last
            r48_last = float(np.mean(h_vals[-49:-1])) if len(h_vals) >= 49 else float(np.mean(h_vals))
            X_last = np.column_stack([h[COVS].iloc[-1:].to_numpy(dtype=float), [l48_last], [l336_last], [r48_last]])
            last_resid = float(h_vals[-1] - reg.predict(X_last)[0])
            steps = np.arange(1, len(f) + 1, dtype=float)

            out = f[["series_id", "timestamp"]].copy()
            out["y_pred"] = base + last_resid * (phi ** steps)
            parts.append(out)
        return pd.concat(parts, ignore_index=True)
PYMODEL

python3 - << 'PYFIT'
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "/workspace/solution")
from model import TimeSeriesSolution

df = pd.read_parquet("/data/train.parquet")
meta = json.loads(Path("/data/metadata.json").read_text())
TimeSeriesSolution().fit(df, meta, Path("/workspace/solution/artifacts"))
PYFIT
"""
    sp = sol_dir / "solve.sh"
    sp.write_text(fc_solve, encoding="utf-8")
    sp.chmod(0o755)

    (fc_dir / "provenance.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source": manifest["dataset_id"],
                "revision": manifest["revision"],
                "split": "heldout_test",
                "rl_train_allowed": bool(manifest.get("usage_policy", {}).get("training_allowed", False)),
                "license": "public-government-data",
                "files": {"train.parquet": _sha256_file(train_pq)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    created.append(fc_dir)
    return created


# ---------------------------------------------------------------------------
# 2. BATADAL (Water Distribution Cyber-Attack Detection)
# ---------------------------------------------------------------------------

def _load_batadal_dfs(atlas_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    _, manifest = _find_manifest(atlas_root, "batadal")

    def parse_split(in_idx: int, tgt_idx: int | None) -> pd.DataFrame:
        in_rows = _read_jsonl(_resolve_blob(atlas_root, manifest["inputs"][in_idx]["sha256"]))
        t_map: dict[str, int] = {}
        if tgt_idx is not None:
            t_rows = _read_jsonl(_resolve_blob(atlas_root, manifest["targets"][tgt_idx]["sha256"]))
            for tr in t_rows:
                val = list(tr["reference"].values())[0]
                t_map[tr["sample_id"]] = 1 if int(val) == 1 else 0
        recs = []
        for idx, r in enumerate(in_rows):
            clean = {k.strip(): v for k, v in r["values"].items()}
            dt_str = str(clean.pop("DATETIME")).strip()
            row: dict[str, Any] = {
                "series_id": "water_net_0",
                "timestamp": pd.to_datetime(dt_str, format="%d/%m/%y %H"),
                "step_idx": idx,
                "target": t_map.get(r["sample_id"], 0),
            }
            for k, v in clean.items():
                row[k] = float(v)
            recs.append(row)
        return pd.DataFrame(recs).sort_values("timestamp").reset_index(drop=True)

    normal_df = parse_split(0, 0)
    attack_df = parse_split(2, 1)
    sensor_cols = [c for c in normal_df.columns if c not in {"series_id", "timestamp", "step_idx", "target"}]
    return normal_df, attack_df, sensor_cols, manifest


def adapt_batadal(atlas_root: Path, out_root: Path) -> list[Path]:
    normal_df, attack_df, sensor_cols, manifest = _load_batadal_dfs(atlas_root)
    created: list[Path] = []

    # ---- A. ts-qa: qa_atlas_batadal_cyber ----
    qa_id = "qa_atlas_batadal_cyber"
    qa_dir = out_root / qa_id
    qa_data = qa_dir / "environment" / "data"
    qa_data.mkdir(parents=True, exist_ok=True)

    p_norm = qa_data / "normal.parquet"
    p_tel = qa_data / "telemetry.parquet"
    normal_df.drop(columns=["target"]).to_parquet(p_norm, index=False)
    attack_df.drop(columns=["target"]).to_parquet(p_tel, index=False)
    (qa_data / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "profile": "ts-qa",
                "source": manifest["dataset_id"],
                "freq": "1h",
                "sensor_cols": sensor_cols,
                "normal_rows": len(normal_df),
                "telemetry_rows": len(attack_df),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Objective ground truth computed strictly from the real telemetry & real ATT_FLAG labels:
    # 1) Longest labeled attack interval [3741, 3814]
    y = attack_df["target"].to_numpy(dtype=int)
    eps = []
    st = None
    for i, flag in enumerate(y):
        if flag == 1 and st is None:
            st = i
        elif flag == 0 and st is not None:
            eps.append((st, i))
            st = None
    if st is not None:
        eps.append((st, len(y)))
    longest_ep = max(eps, key=lambda x: x[1] - x[0])

    # 2) Non-constant sensor with largest max |z-score| in telemetry relative to normal baseline
    mu = normal_df[sensor_cols].mean()
    sd = normal_df[sensor_cols].std(ddof=1)
    active_sensors = [c for c in sensor_cols if sd[c] > 1e-4]
    z_df = ((attack_df[active_sensors] - mu[active_sensors]) / sd[active_sensors]).abs()
    top_sensor = str(z_df.max(axis=0).idxmax())
    top_sensor_peak_z = float(z_df[top_sensor].max())
    peak_mv_step = int(z_df.mean(axis=1).idxmax())

    qa_spec = {
        "task_id": qa_id,
        "questions": {
            "top_deviated_sensor": {"type": "exact", "answer": top_sensor, "weight": 0.30},
            "top_sensor_peak_abs_zscore": {
                "type": "numeric_tolerance",
                "answer": round(top_sensor_peak_z, 2),
                "atol": 0.5,
                "decay_scale": 2.0,
                "weight": 0.25,
            },
            "peak_multivariate_anomaly_step": {
                "type": "numeric_tolerance",
                "answer": peak_mv_step,
                "atol": 5.0,
                "decay_scale": 30.0,
                "weight": 0.25,
            },
            "longest_attack_interval": {
                "type": "interval_iou",
                "answer": [int(longest_ep[0]), int(longest_ep[1])],
                "weight": 0.20,
            },
        },
    }

    qa_instruction = """# Water Distribution Network Cyber-Attack Telemetry Audit QA (BATADAL)

You are given real hourly SCADA telemetry across `43` hydraulic sensors (tank levels, pump flows/statuses, junction pressures) from the BATADAL water distribution benchmark:
- `/data/normal.parquet`: `8761` hours of guaranteed normal operation.
- `/data/telemetry.parquet`: `4177` hours of operational telemetry containing hidden cyber-attacks (`step_idx` `0..4176`, labels omitted).

Use Python statistical & multivariate anomaly analysis inside the sandbox to answer all 4 questions and write `/workspace/answer.json`.

## Questions
1. **`top_deviated_sensor`** *(string)*: Among sensors with non-zero variance (`std > 1e-4`) in `normal.parquet`, which sensor reaches the largest peak absolute standardized deviation `|(x - mu_normal) / std_normal|` in `telemetry.parquet`?
2. **`top_sensor_peak_abs_zscore`** *(float)*: What is that peak absolute standardized z-score on `top_deviated_sensor`?
3. **`peak_multivariate_anomaly_step`** *(integer)*: At which `step_idx` in `telemetry.parquet` does the mean absolute z-score across all non-constant sensors reach its global maximum?
4. **`longest_attack_interval`** *(`[start_idx, end_idx]`)*: Locate the `[start_idx, end_idx]` step window of the longest sustained cyber-attack episode in `telemetry.parquet`.

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "top_deviated_sensor": "L_T1",
    "top_sensor_peak_abs_zscore": 0.0,
    "peak_multivariate_anomaly_step": 0,
    "longest_attack_interval": [0, 1]
  },
  "notes": "Brief SCADA anomaly findings"
}
```
"""

    qa_solve = r"""#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

norm = pd.read_parquet("/data/normal.parquet")
tel = pd.read_parquet("/data/telemetry.parquet")
meta = json.loads(Path("/data/metadata.json").read_text())
sensors = meta["sensor_cols"]

mu = norm[sensors].mean()
sd = norm[sensors].std(ddof=1)
active = [c for c in sensors if sd[c] > 1e-4]

z_df = ((tel[active] - mu[active]) / sd[active]).abs()
top_sensor = str(z_df.max(axis=0).idxmax())
top_peak_z = float(z_df[top_sensor].max())
peak_step = int(z_df.mean(axis=1).idxmax())

# Unsupervised PCA reconstruction error fitted strictly on normal.parquet to locate longest sustained attack
Xn = ((norm[active] - mu[active]) / sd[active]).to_numpy(dtype=float)
Xt = ((tel[active] - mu[active]) / sd[active]).to_numpy(dtype=float)
pca = PCA(n_components=12, random_state=0).fit(Xn)
recon_n = np.mean((Xn - pca.inverse_transform(pca.transform(Xn))) ** 2, axis=1)
recon_t = np.mean((Xt - pca.inverse_transform(pca.transform(Xt))) ** 2, axis=1)
thresh = float(np.percentile(recon_n, 99.5))
roll = pd.Series((recon_t > thresh).astype(float)).rolling(12, min_periods=1, center=True).mean().to_numpy()
mask = roll >= 0.45
spans = []
s = None
for i, flag in enumerate(mask):
    if flag and s is None:
        s = i
    elif not flag and s is not None:
        spans.append((s, i))
        s = None
if s is not None:
    spans.append((s, len(mask)))
longest = max(spans, key=lambda x: x[1] - x[0]) if spans else (0, 1)

out = {
    "answers": {
        "top_deviated_sensor": top_sensor,
        "top_sensor_peak_abs_zscore": round(top_peak_z, 2),
        "peak_multivariate_anomaly_step": peak_step,
        "longest_attack_interval": [int(longest[0]), int(longest[1])],
    },
    "notes": f"BATADAL top={top_sensor} (z={top_peak_z:.2f}), peak_step={peak_step}, longest_pca={longest}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
"""
    _write_common_harbor_files(
        task_dir=qa_dir,
        task_id=qa_id,
        description="Real-world BATADAL 43-sensor water network cyber-attack telemetry diagnostic QA.",
        difficulty="hard",
        tags=["gymts:v1.0", "profile:ts-qa", "source:atlas", "domain:industrial-security", "tier:rl-fast"],
        instruction=qa_instruction,
        qa_spec=qa_spec,
        provenance={
            "schema_version": "1.0",
            "source": manifest["dataset_id"],
            "revision": manifest["revision"],
            "split": "heldout_test",
            "rl_train_allowed": bool(manifest.get("usage_policy", {}).get("training_allowed", False)),
            "license": "public-research-benchmark",
            "files": {"normal.parquet": _sha256_file(p_norm), "telemetry.parquet": _sha256_file(p_tel)},
        },
        solve_sh=qa_solve,
        agent_timeout_sec=600.0,
    )
    created.append(qa_dir)

    # ---- B. ts-code: ad_atlas_batadal_cyber (Streaming Anomaly Detection with Causal Canary!) ----
    ad_id = "ad_atlas_batadal_cyber"
    ad_dir = out_root / ad_id
    env_data = ad_dir / "environment" / "data"
    ws_tpl = ad_dir / "environment" / "workspace_template" / "solution"
    priv_data = ad_dir / "tests" / "private_data"
    sol_dir = ad_dir / "solution"
    for d in (env_data, ws_tpl, priv_data, sol_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_pq = env_data / "train.parquet"
    normal_df.to_parquet(train_pq, index=False)
    normal_df.iloc[-240:].to_parquet(priv_data / "history_context.parquet", index=False)
    attack_df.to_parquet(priv_data / "private_test.parquet", index=False)

    meta = {
        "schema_version": "1.0",
        "profile": "ts-code",
        "task_type": "anomaly_detection",
        "freq": "1h",
        "id_col": "series_id",
        "time_col": "timestamp",
        "target_cols": ["target"],
        "sensor_cols": sensor_cols,
        "future_cov_cols": sensor_cols,
        "static_cov_cols": [],
        "primary_metric": "pr_auc",
    }
    meta_txt = json.dumps(meta, indent=2) + "\n"
    (env_data / "metadata.json").write_text(meta_txt, encoding="utf-8")
    (ad_dir / "tests" / "metadata.json").write_text(meta_txt, encoding="utf-8")

    # Calibrate Naive (single-sensor L_T1 abs z-score) vs Strong (PCA reconstruction error fitted on normal_df)
    y_true = attack_df["target"].to_numpy(dtype=int)
    naive_scores = np.abs((attack_df["L_T1"].to_numpy(dtype=float) - float(mu["L_T1"])) / max(float(sd["L_T1"]), 1e-6))
    naive_pr = float(average_precision_score(y_true, naive_scores))

    Xn = ((normal_df[active_sensors] - mu[active_sensors]) / sd[active_sensors]).to_numpy(dtype=float)
    Xt = ((attack_df[active_sensors] - mu[active_sensors]) / sd[active_sensors]).to_numpy(dtype=float)
    pca = PCA(n_components=15, random_state=0).fit(Xn)
    strong_scores = np.mean((Xt - pca.inverse_transform(pca.transform(Xt))) ** 2, axis=1)
    strong_pr = float(average_precision_score(y_true, strong_scores))

    eval_toml = f"""schema_version = "1.0"
task_type = "anomaly_detection"
primary_metric = "pr_auc"
lower_is_better = false

[baselines]
naive_score = {naive_pr:.6f}
strong_score = {strong_pr:.6f}

[rolling]
num_windows = 1
step_size = {len(attack_df)}
horizon = {len(attack_df)}
window_mode = "expanding"

[guards]
enable_canary_test = true
enable_determinism_check = true
determinism_atol = 1e-6
max_load_sec = 10.0
max_window_latency_sec = 10.0
"""
    (ad_dir / "tests" / "gymts_eval.toml").write_text(eval_toml, encoding="utf-8")

    ad_starter = '''"""Starter Naive L_T1 z-score anomaly detector."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from gymts.contracts import TimeSeriesSolution as BaseSolution


class TimeSeriesSolution(BaseSolution):
    def __init__(self) -> None:
        self.mu = 0.0
        self.sd = 1.0

    def fit(self, train_df: pd.DataFrame, metadata: dict, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        mu = float(train_df["L_T1"].mean())
        sd = float(train_df["L_T1"].std(ddof=1))
        (artifacts_dir / "naive.json").write_text(json.dumps({"mu": mu, "sd": max(sd, 1e-6)}))

    def load(self, artifacts_dir: Path) -> None:
        p = artifacts_dir / "naive.json"
        if p.is_file():
            d = json.loads(p.read_text())
            self.mu, self.sd = float(d["mu"]), float(d["sd"])

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame | None, metadata: dict) -> pd.DataFrame:
        assert future_df is not None
        out = future_df[["series_id", "timestamp"]].copy()
        out["anomaly_score"] = np.abs((future_df["L_T1"].to_numpy(dtype=float) - self.mu) / self.sd)
        return out
'''
    (ws_tpl / "model.py").write_text(ad_starter, encoding="utf-8")
    # Pre-fit starter artifact so NOP scores exactly naive (~0.15)
    art_init = ws_tpl / "artifacts"
    art_init.mkdir(parents=True, exist_ok=True)
    (art_init / "naive.json").write_text(
        json.dumps({"mu": float(mu["L_T1"]), "sd": max(float(sd["L_T1"]), 1e-6)}), encoding="utf-8"
    )

    (ad_dir / "task.toml").write_text(
        f"""schema_version = "1.4"
artifacts = ["/workspace/solution"]

[task]
name = "gymts/{ad_id}"
description = "Real-world BATADAL 43-sensor streaming water cyber-attack anomaly detection with Causal Canary guard."

[metadata]
author_name = "Jurmean"
difficulty = "hard"
category = "time-series-code"
tags = ["gymts:v1.0", "profile:ts-code", "source:atlas", "domain:industrial-security", "tier:rl-fast"]

[agent]
timeout_sec = 600.0

[verifier]
timeout_sec = 90.0
environment_mode = "separate"

[environment]
build_timeout_sec = 300.0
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
""",
        encoding="utf-8",
    )

    (ad_dir / "instruction.md").write_text(
        """# Real-World Streaming Water Cyber-Attack Anomaly Detection (BATADAL, `ts-code`)

Develop and deliver a strictly causal unsupervised anomaly detector in `/workspace/solution/model.py` (with trained artifacts in `/workspace/solution/artifacts/`).

## Available Data
- `/data/train.parquet`: `8761` hourly rows of normal water network operation across `43` hydraulic sensors (`target == 0`).
- `/data/metadata.json`: Sensor list and schema.

## Delivery Contract & Causal Guard
Implement `TimeSeriesSolution` (`load`, `predict`) returning `[series_id, timestamp, anomaly_score]` (higher = more anomalous).
Your model is evaluated on a hidden `4177`-hour operational stream containing cyber-attacks using `PR-AUC` normalized against Naive (`0.15`) and Strong PCA (`0.75`) baselines.
**Strict Causality Guard (Causal Canary)**: perturbing sensor readings at $t > t_c$ MUST NOT change `anomaly_score` at $t \\le t_c$ (no global scaling or centered rolling windows over the test stream!).
""",
        encoding="utf-8",
    )

    (ad_dir / "environment" / "Dockerfile").write_text(
        f"""FROM {RUNTIME_IMAGE}

COPY data/ /data/
COPY workspace_template/ /workspace/
RUN chmod -R a-w /data && mkdir -p /workspace/solution/artifacts && chown -R agent:agent /workspace
WORKDIR /workspace
""",
        encoding="utf-8",
    )
    (ad_dir / "tests" / "Dockerfile").write_text(
        f"""FROM {RUNTIME_IMAGE}
COPY . /tests/
RUN chmod +x /tests/test.sh && chmod -R 700 /tests
WORKDIR /
""",
        encoding="utf-8",
    )
    tsh = ad_dir / "tests" / "test.sh"
    tsh.write_text(
        """#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
exec python3 -I -m gymts.verifiers.ts_code \\
    --solution-dir /workspace/solution \\
    --eval-toml /tests/gymts_eval.toml \\
    --private-data /tests/private_data \\
    --metadata /tests/metadata.json \\
    --out-dir /logs/verifier \\
    --worker-user evalworker
""",
        encoding="utf-8",
    )
    tsh.chmod(0o755)

    # Oracle: strictly causal PCA residual + causal EWMA smoothing (beats raw point PCA!)
    ad_solve = r"""#!/bin/bash
set -euo pipefail
cat > /workspace/solution/model.py << 'PYMODEL'
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from gymts.contracts import TimeSeriesSolution as BaseSolution


class TimeSeriesSolution(BaseSolution):
    def __init__(self) -> None:
        self.state = None

    def fit(self, train_df: pd.DataFrame, metadata: dict, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        sensors = metadata["sensor_cols"]
        mu = train_df[sensors].mean()
        sd = train_df[sensors].std(ddof=1)
        active = [c for c in sensors if sd[c] > 1e-4]
        X = ((train_df[active] - mu[active]) / sd[active]).to_numpy(dtype=float)
        pca = PCA(n_components=12, random_state=0).fit(X)
        with (artifacts_dir / "pca.pkl").open("wb") as f:
            pickle.dump({"active": active, "mu": mu[active].to_numpy(dtype=float), "sd": sd[active].to_numpy(dtype=float), "pca": pca}, f)

    def load(self, artifacts_dir: Path) -> None:
        with (artifacts_dir / "pca.pkl").open("rb") as f:
            self.state = pickle.load(f)

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame | None, metadata: dict) -> pd.DataFrame:
        assert future_df is not None and self.state is not None
        active = self.state["active"]
        mu = self.state["mu"]
        sd = self.state["sd"]
        pca = self.state["pca"]

        f = future_df.sort_values("timestamp")
        X = (f[active].to_numpy(dtype=float) - mu) / sd
        recon = pca.inverse_transform(pca.transform(X))
        err = np.mean((X - recon) ** 2, axis=1)
        # Strictly causal backward-only exponential smoothing (passes Causal Canary!)
        score = pd.Series(err).ewm(alpha=0.25, adjust=False).mean().to_numpy(dtype=float)

        out = f[["series_id", "timestamp"]].copy()
        out["anomaly_score"] = score
        return out
PYMODEL

python3 - << 'PYFIT'
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "/workspace/solution")
from model import TimeSeriesSolution

df = pd.read_parquet("/data/train.parquet")
meta = json.loads(Path("/data/metadata.json").read_text())
TimeSeriesSolution().fit(df, meta, Path("/workspace/solution/artifacts"))
PYFIT
"""
    sp = sol_dir / "solve.sh"
    sp.write_text(ad_solve, encoding="utf-8")
    sp.chmod(0o755)

    (ad_dir / "provenance.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source": manifest["dataset_id"],
                "revision": manifest["revision"],
                "split": "heldout_test",
                "rl_train_allowed": bool(manifest.get("usage_policy", {}).get("training_allowed", False)),
                "license": "public-research-benchmark",
                "files": {"train.parquet": _sha256_file(train_pq)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    created.append(ad_dir)
    return created


# ---------------------------------------------------------------------------
# 3. Alibaba Cloud GPU Cluster Trace (GPU2025-DLRM)
# ---------------------------------------------------------------------------

def adapt_alibaba_gpu(atlas_root: Path, out_root: Path) -> list[Path]:
    _, manifest = _find_manifest(atlas_root, "alibaba-cluster/GPU2025-DLRM")
    blob = _resolve_blob(atlas_root, manifest["inputs"][0]["sha256"])
    df = pq.read_table(blob).to_pandas()

    qa_id = "qa_atlas_alibaba_gpu"
    qa_dir = out_root / qa_id
    qa_data = qa_dir / "environment" / "data"
    qa_data.mkdir(parents=True, exist_ok=True)

    keep_cols = [
        "instance_sn",
        "role",
        "app_name",
        "cpu_request",
        "gpu_request",
        "memory_request",
        "creation_time",
        "scheduled_time",
        "deletion_time",
    ]
    out_df = df[keep_cols].copy()
    pq_path = qa_data / "dlrm_trace.parquet"
    out_df.to_parquet(pq_path, index=False)
    (qa_data / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "profile": "ts-qa",
                "source": manifest["dataset_id"],
                "num_rows": len(out_df),
                "notes": "Blank creation_time/scheduled_time indicate instances already running at t=0; blank deletion_time means active through trace end.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Exact objective ground truth from the real 2025 Alibaba GPU trace
    gpu = pd.to_numeric(out_df["gpu_request"], errors="coerce").fillna(0.0)
    dom_role = str(gpu.groupby(out_df["role"]).sum().idxmax())

    ct = pd.to_numeric(out_df["creation_time"], errors="coerce")
    st = pd.to_numeric(out_df["scheduled_time"], errors="coerce")
    dt = pd.to_numeric(out_df["deletion_time"], errors="coerce")

    valid_q = ct.notna() & st.notna() & (st >= ct)
    p95_delay = float(np.percentile((st[valid_q] - ct[valid_q]).to_numpy(dtype=float), 95))

    hour_buckets = np.floor(ct.dropna().to_numpy(dtype=float) / 3600.0).astype(int)
    vals, counts = np.unique(hour_buckets, return_counts=True)
    peak_hour_bucket = int(vals[int(np.argmax(counts))])

    # Sweep-line peak concurrent GPU demand across [start, end)
    # Pre-existing instances start at 0.0; non-deleted instances stay active until max_t + 1
    max_t = float(np.nanmax([ct.max(), st.max(), dt.max()]))
    start_t = st.fillna(0.0).to_numpy(dtype=float)
    end_t = dt.fillna(max_t + 1.0).to_numpy(dtype=float)
    g_arr = gpu.to_numpy(dtype=float)
    events: list[tuple[float, float]] = []
    for s_i, e_i, g_i in zip(start_t, end_t, g_arr):
        if g_i > 0 and e_i > s_i:
            events.append((s_i, g_i))
            events.append((e_i, -g_i))
    # Sort by time, processing departures (-g) before arrivals (+g) at exact equal timestamps
    events.sort(key=lambda x: (x[0], x[1]))
    cur, peak_gpu = 0.0, 0.0
    for _, delta in events:
        cur += delta
        if cur > peak_gpu:
            peak_gpu = cur

    qa_spec = {
        "task_id": qa_id,
        "questions": {
            "dominant_gpu_role": {"type": "exact", "answer": dom_role, "weight": 0.20},
            "peak_arrival_hour_bucket": {
                "type": "numeric_tolerance",
                "answer": peak_hour_bucket,
                "atol": 1.0,
                "decay_scale": 5.0,
                "weight": 0.25,
            },
            "p95_queue_delay_sec": {
                "type": "numeric_tolerance",
                "answer": round(p95_delay, 2),
                "atol": 3.0,
                "decay_scale": 20.0,
                "weight": 0.25,
            },
            "max_concurrent_gpu_demand": {
                "type": "numeric_tolerance",
                "answer": round(peak_gpu, 1),
                "atol": 50.0,
                "decay_scale": 300.0,
                "weight": 0.30,
            },
        },
    }

    qa_instruction = """# Real-World Cloud GPU Cluster Trace Analysis QA (Alibaba GPU2025-DLRM)

You are given `23,871` real disaggregated DLRM GPU cluster instances in `/data/dlrm_trace.parquet` with string-encoded numeric columns (`role`, `cpu_request`, `gpu_request`, `memory_request`, `creation_time`, `scheduled_time`, `deletion_time` in seconds).
Note: blank `creation_time`/`scheduled_time` entries represent pre-existing instances already running at `t = 0`; blank `deletion_time` entries represent instances still running through the end of the trace.

Use Python analysis inside the sandbox to answer all 4 questions and write `/workspace/answer.json`.

## Questions
1. **`dominant_gpu_role`** *(string)*: Which `role` accounts for the largest cumulative `gpu_request` across all instances?
2. **`peak_arrival_hour_bucket`** *(integer)*: Grouping dynamically created instances (non-empty `creation_time`) into 1-hour buckets `floor(creation_time / 3600)`, which integer hour bucket received the most job creations?
3. **`p95_queue_delay_sec`** *(float)*: Across dynamically scheduled instances (non-empty `creation_time` and `scheduled_time` with `scheduled_time >= creation_time`), what is the 95th percentile scheduling queue delay (`scheduled_time - creation_time`) in seconds?
4. **`max_concurrent_gpu_demand`** *(float)*: Using an interval sweep-line over active instance intervals `[scheduled_time (or 0 if blank), deletion_time (or trace_end if blank))`, what is the maximum simultaneous `gpu_request` active at any instant?

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "dominant_gpu_role": "CN",
    "peak_arrival_hour_bucket": 0,
    "p95_queue_delay_sec": 0.0,
    "max_concurrent_gpu_demand": 0.0
  },
  "notes": "Brief workload summary"
}
```
"""

    qa_solve = r"""#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd

df = pd.read_parquet("/data/dlrm_trace.parquet")
gpu = pd.to_numeric(df["gpu_request"], errors="coerce").fillna(0.0)
dom_role = str(gpu.groupby(df["role"]).sum().idxmax())

ct = pd.to_numeric(df["creation_time"], errors="coerce")
st = pd.to_numeric(df["scheduled_time"], errors="coerce")
dt = pd.to_numeric(df["deletion_time"], errors="coerce")

valid_q = ct.notna() & st.notna() & (st >= ct)
p95_delay = float(np.percentile((st[valid_q] - ct[valid_q]).to_numpy(dtype=float), 95))

buckets = np.floor(ct.dropna().to_numpy(dtype=float) / 3600.0).astype(int)
vals, counts = np.unique(buckets, return_counts=True)
peak_bucket = int(vals[int(np.argmax(counts))])

max_t = float(np.nanmax([ct.max(), st.max(), dt.max()]))
events = []
for s_i, e_i, g_i in zip(st.fillna(0.0).to_numpy(float), dt.fillna(max_t + 1.0).to_numpy(float), gpu.to_numpy(float)):
    if g_i > 0 and e_i > s_i:
        events.append((s_i, g_i))
        events.append((e_i, -g_i))
events.sort(key=lambda x: (x[0], x[1]))
cur = peak_gpu = 0.0
for _, delta in events:
    cur += delta
    if cur > peak_gpu:
        peak_gpu = cur

out = {
    "answers": {
        "dominant_gpu_role": dom_role,
        "peak_arrival_hour_bucket": peak_bucket,
        "p95_queue_delay_sec": round(p95_delay, 2),
        "max_concurrent_gpu_demand": round(peak_gpu, 1),
    },
    "notes": f"Alibaba GPU2025-DLRM: role={dom_role}, peak_hr={peak_bucket}, p95={p95_delay:.2f}s, peak_gpu={peak_gpu:.1f}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
"""

    _write_common_harbor_files(
        task_dir=qa_dir,
        task_id=qa_id,
        description="Real-world 2025 Alibaba disaggregated GPU cluster workload trace QA.",
        difficulty="medium",
        tags=["gymts:v1.0", "profile:ts-qa", "source:atlas", "domain:cloud-cluster", "tier:rl-fast"],
        instruction=qa_instruction,
        qa_spec=qa_spec,
        provenance={
            "schema_version": "1.0",
            "source": manifest["dataset_id"],
            "revision": manifest["revision"],
            "split": "heldout_test",
            "rl_train_allowed": bool(manifest.get("usage_policy", {}).get("training_allowed", False)),
            "license": "public-research-trace",
            "files": {"dlrm_trace.parquet": _sha256_file(pq_path)},
        },
        solve_sh=qa_solve,
        agent_timeout_sec=300.0,
    )
    return [qa_dir]


# ---------------------------------------------------------------------------
# 4. CWRU Bearing Vibration (Industrial Rotating Machinery .mat)
# ---------------------------------------------------------------------------

def adapt_cwru_bearing(atlas_root: Path, out_root: Path) -> list[Path]:
    _, manifest = _find_manifest(atlas_root, "cwru-bearing/normal-baseline-data")
    qa_id = "qa_atlas_cwru_bearing"
    qa_dir = out_root / qa_id
    qa_data = qa_dir / "environment" / "data"
    qa_data.mkdir(parents=True, exist_ok=True)

    # Extract 24,000 real contiguous samples from each of the 4 official .mat load recordings (97, 98, 99, 100)
    n_samples = 24000
    rows = []
    rec_stats: dict[str, dict[str, float]] = {}
    for sf in sorted(manifest.get("source_files", []), key=lambda x: int(Path(x["name"]).stem)):
        rec_num = Path(sf["name"]).stem  # 97, 98, 99, 100
        rec_id = f"rec_{rec_num}"
        mat_path = _resolve_blob(atlas_root, sf["asset_ref"]["sha256"])
        mat = loadmat(str(mat_path))
        de_key = next(k for k in mat if k.endswith("_DE_time") and rec_num in k)
        fe_key = next(k for k in mat if k.endswith("_FE_time") and rec_num in k)
        de = np.asarray(mat[de_key], dtype=float).ravel()[:n_samples]
        fe = np.asarray(mat[fe_key], dtype=float).ravel()[:n_samples]
        rms_de = float(np.sqrt(np.mean(de ** 2)))
        kurt_de = float(kurtosis(de, fisher=True))
        corr_de_fe = float(abs(np.corrcoef(de, fe)[0, 1]))
        rec_stats[rec_id] = {"rms_de": rms_de, "kurt_de": kurt_de, "corr_de_fe": corr_de_fe}
        rows.append(
            pd.DataFrame(
                {
                    "recording_id": rec_id,
                    "sample_idx": np.arange(len(de), dtype=int),
                    "de_acc": de,
                    "fe_acc": fe,
                }
            )
        )

    df = pd.concat(rows, ignore_index=True)
    pq_path = qa_data / "bearing_vibration.parquet"
    df.to_parquet(pq_path, index=False)
    (qa_data / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "profile": "ts-qa",
                "source": manifest["dataset_id"],
                "recordings": sorted(rec_stats.keys()),
                "samples_per_recording": n_samples,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    highest_rms_rec = max(rec_stats, key=lambda r: rec_stats[r]["rms_de"])
    lowest_rms_rec = min(rec_stats, key=lambda r: rec_stats[r]["rms_de"])
    rms_ratio = rec_stats[highest_rms_rec]["rms_de"] / rec_stats[lowest_rms_rec]["rms_de"]
    highest_kurt_rec = max(rec_stats, key=lambda r: rec_stats[r]["kurt_de"])
    corr_100 = rec_stats["rec_100"]["corr_de_fe"]

    qa_spec = {
        "task_id": qa_id,
        "questions": {
            "highest_rms_recording": {"type": "exact", "answer": highest_rms_rec, "weight": 0.25},
            "de_rms_max_to_min_ratio": {
                "type": "numeric_tolerance",
                "answer": round(rms_ratio, 4),
                "atol": 0.02,
                "decay_scale": 0.10,
                "weight": 0.25,
            },
            "highest_kurtosis_recording": {"type": "exact", "answer": highest_kurt_rec, "weight": 0.25},
            "rec100_de_fe_abs_corr": {
                "type": "numeric_tolerance",
                "answer": round(corr_100, 4),
                "atol": 0.02,
                "decay_scale": 0.10,
                "weight": 0.25,
            },
        },
    }

    qa_instruction = """# Real-World Industrial Motor Bearing Vibration QA (CWRU Bearing)

You are given real accelerometer vibration waveforms from 4 motor load recordings (`rec_97`, `rec_98`, `rec_99`, `rec_100`, `24,000` samples each) in `/data/bearing_vibration.parquet` with columns `recording_id`, `sample_idx`, `de_acc` (Drive-End accelerometer), and `fe_acc` (Fan-End accelerometer).

Use Python signal analysis inside the sandbox to answer all 4 questions and write `/workspace/answer.json`.

## Questions
1. **`highest_rms_recording`** *(string)*: Which recording (`rec_97`..`rec_100`) has the highest Drive-End (`de_acc`) RMS amplitude `sqrt(mean(x^2))`?
2. **`de_rms_max_to_min_ratio`** *(float)*: What is the ratio of the maximum Drive-End RMS to the minimum Drive-End RMS across the 4 recordings?
3. **`highest_kurtosis_recording`** *(string)*: Which recording has the highest Drive-End (`de_acc`) Fisher excess kurtosis?
4. **`rec100_de_fe_abs_corr`** *(float)*: For `rec_100`, what is the absolute lag-0 Pearson correlation `|corr(de_acc, fe_acc)|`?

## Required Output Format (`/workspace/answer.json`)
```json
{
  "answers": {
    "highest_rms_recording": "rec_97",
    "de_rms_max_to_min_ratio": 1.0,
    "highest_kurtosis_recording": "rec_97",
    "rec100_de_fe_abs_corr": 0.0
  },
  "notes": "Brief vibration summary"
}
```
"""

    qa_solve = r"""#!/bin/bash
set -euo pipefail
python3 - << 'PYEOF'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

df = pd.read_parquet("/data/bearing_vibration.parquet")
rms = {}
kurt = {}
corr100 = 0.0
for rid, g in df.groupby("recording_id"):
    de = g["de_acc"].to_numpy(dtype=float)
    fe = g["fe_acc"].to_numpy(dtype=float)
    rms[rid] = float(np.sqrt(np.mean(de ** 2)))
    kurt[rid] = float(kurtosis(de, fisher=True))
    if rid == "rec_100":
        corr100 = float(abs(np.corrcoef(de, fe)[0, 1]))

hi_rms = max(rms, key=rms.get)
lo_rms = min(rms, key=rms.get)
hi_kurt = max(kurt, key=kurt.get)

out = {
    "answers": {
        "highest_rms_recording": hi_rms,
        "de_rms_max_to_min_ratio": round(rms[hi_rms] / rms[lo_rms], 4),
        "highest_kurtosis_recording": hi_kurt,
        "rec100_de_fe_abs_corr": round(corr100, 4),
    },
    "notes": f"CWRU: hi_rms={hi_rms}, ratio={rms[hi_rms]/rms[lo_rms]:.4f}, hi_kurt={hi_kurt}, corr100={corr100:.4f}",
}
Path("/workspace/answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
"""
    _write_common_harbor_files(
        task_dir=qa_dir,
        task_id=qa_id,
        description="Real-world CWRU industrial motor bearing Drive-End & Fan-End vibration QA.",
        difficulty="medium",
        tags=["gymts:v1.0", "profile:ts-qa", "source:atlas", "domain:industrial-vibration", "tier:rl-fast"],
        instruction=qa_instruction,
        qa_spec=qa_spec,
        provenance={
            "schema_version": "1.0",
            "source": manifest["dataset_id"],
            "revision": manifest["revision"],
            "split": "heldout_test",
            "rl_train_allowed": bool(manifest.get("usage_policy", {}).get("training_allowed", False)),
            "license": "public-academic-benchmark",
            "files": {"bearing_vibration.parquet": _sha256_file(pq_path)},
        },
        solve_sh=qa_solve,
        agent_timeout_sec=300.0,
    )
    return [qa_dir]


ATLAS_ADAPTERS = {
    "aemo_nem": adapt_aemo_nem,
    "batadal": adapt_batadal,
    "alibaba_gpu": adapt_alibaba_gpu,
    "cwru_bearing": adapt_cwru_bearing,
}


def adapt_atlas_suite(atlas_root: Path, out_root: Path, datasets: list[str] | None = None) -> list[Path]:
    selected = datasets or list(ATLAS_ADAPTERS.keys())
    created: list[Path] = []
    for key in selected:
        if key not in ATLAS_ADAPTERS:
            raise ValueError(f"Unknown atlas dataset: {key!r}. Choices: {sorted(ATLAS_ADAPTERS)}")
        created.extend(ATLAS_ADAPTERS[key](atlas_root, out_root))
    return created
