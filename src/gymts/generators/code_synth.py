"""Zero-contamination synthetic ts-code benchmark generator (GymTS-Omni ready).

Generates a multi-origin rolling-origin multivariate forecasting task with:
- known future covariates (calendar + scheduled event indicator)
- past-only covariates (stripped from future_df at test time)
- physically isolated private_data/ inside tests/ (never exposed to Agent)
- calibrated seasonal-24 Naive baseline and Ridge Strong baseline
- starter workspace template + real Oracle solution
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gymts.generators.qa_synth import RUNTIME_IMAGE, _sha256_file
from gymts.reward import compute_metric


def build_multivar_forecast_code_task(
    out_root: Path,
    seed: int = 20261210,
    split: str = "heldout_test",
    rl_train_allowed: bool = False,
    task_id: str = "fcst_synth_multivar_24h",
) -> Path:
    task_dir = out_root / task_id
    env_data = task_dir / "environment" / "data"
    ws_tpl = task_dir / "environment" / "workspace_template" / "solution"
    priv_data = task_dir / "tests" / "private_data"
    sol_dir = task_dir / "solution"

    for d in (env_data, ws_tpl, priv_data, sol_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n_train = 1200   # 50 days hourly
    n_test = 168     # 7 days -> 4 rolling windows of horizon 24, stride 24 (plus tail)
    n_total = n_train + n_test
    t = np.arange(n_total, dtype=float)
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=n_total, freq="1h")

    # Known future covariates
    hour_sin = np.sin(2 * np.pi * (t % 24.0) / 24.0)
    hour_cos = np.cos(2 * np.pi * (t % 24.0) / 24.0)
    dow_sin = np.sin(2 * np.pi * ((t // 24.0) % 7.0) / 7.0)
    is_event = ((rng.random(n_total) < 0.08) & ((t % 24) >= 10) & ((t % 24) <= 20)).astype(float)

    # Past-only exogenous driver (only observed in history_df, NOT in future_df)
    temp = 18.0 + 6.0 * np.sin(2 * np.pi * t / 24.0 - 1.0) + np.cumsum(rng.normal(0.0, 0.12, size=n_total))
    # Smooth AR(1) latent demand state
    ar = np.zeros(n_total)
    eps = rng.normal(0.0, 0.45, size=n_total)
    for k in range(1, n_total):
        ar[k] = 0.72 * ar[k - 1] + eps[k]

    # Target combines seasonality, nonlinear event surge, slow thermal trend, and AR dynamics
    target = (
        50.0
        + 8.5 * hour_sin
        - 4.2 * hour_cos
        + 3.1 * dow_sin
        + 9.5 * is_event
        + 0.35 * (temp - 18.0)
        + ar
    )

    full_df = pd.DataFrame(
        {
            "series_id": "grid_zone_0",
            "timestamp": timestamps,
            "target": target,
            "past_cov_temp": temp,
            "future_cov_hour_sin": hour_sin,
            "future_cov_hour_cos": hour_cos,
            "future_cov_dow_sin": dow_sin,
            "future_cov_is_event": is_event,
        }
    )

    train_df = full_df.iloc[:n_train].copy()
    priv_test_df = full_df.iloc[n_train:].copy()

    train_pq = env_data / "train.parquet"
    train_df.to_parquet(train_pq, index=False)
    train_df.iloc[-336:].to_parquet(priv_data / "history_context.parquet", index=False)
    priv_test_df.to_parquet(priv_data / "private_test.parquet", index=False)

    metadata = {
        "schema_version": "1.0",
        "profile": "ts-code",
        "task_type": "forecasting",
        "freq": "1h",
        "horizon": 24,
        "id_col": "series_id",
        "time_col": "timestamp",
        "target_cols": ["target"],
        "past_cov_cols": ["past_cov_temp"],
        "future_cov_cols": [
            "future_cov_hour_sin",
            "future_cov_hour_cos",
            "future_cov_dow_sin",
            "future_cov_is_event",
        ],
        "static_cov_cols": [],
        "primary_metric": "mase",
    }
    meta_txt = json.dumps(metadata, indent=2) + "\n"
    (env_data / "metadata.json").write_text(meta_txt, encoding="utf-8")
    (task_dir / "tests" / "metadata.json").write_text(meta_txt, encoding="utf-8")

    # Calibrate deterministic Naive (seasonal-24) and Strong (Ridge on future_cov + lag24 level) baselines
    hist_vals = train_df.iloc[-336:]["target"].to_numpy(dtype=float)
    mase_scale = float(np.mean(np.abs(hist_vals[24:] - hist_vals[:-24])))

    naive_trues, naive_preds = [], []
    strong_preds = []
    # Fit a simple Ridge baseline on train_df
    from sklearn.linear_model import Ridge

    tr_lag24 = train_df["target"].shift(24).bfill().to_numpy()
    X_tr = np.column_stack(
        [
            train_df["future_cov_hour_sin"].to_numpy(),
            train_df["future_cov_hour_cos"].to_numpy(),
            train_df["future_cov_dow_sin"].to_numpy(),
            train_df["future_cov_is_event"].to_numpy(),
            tr_lag24,
        ]
    )
    ridge = Ridge(alpha=1.0).fit(X_tr, train_df["target"].to_numpy())

    for k in range(4):
        s0 = n_train + k * 24
        s1 = s0 + 24
        hist_win = full_df.iloc[:s0]
        fut_win = full_df.iloc[s0:s1]
        y_t = fut_win["target"].to_numpy()
        y_naive = hist_win["target"].iloc[-24:].to_numpy()
        X_f = np.column_stack(
            [
                fut_win["future_cov_hour_sin"].to_numpy(),
                fut_win["future_cov_hour_cos"].to_numpy(),
                fut_win["future_cov_dow_sin"].to_numpy(),
                fut_win["future_cov_is_event"].to_numpy(),
                y_naive,
            ]
        )
        naive_trues.append(y_t)
        naive_preds.append(y_naive)
        strong_preds.append(ridge.predict(X_f))

    naive_mase = compute_metric(np.concatenate(naive_trues), np.concatenate(naive_preds), "mase", mase_scale=mase_scale)
    strong_mase = compute_metric(np.concatenate(naive_trues), np.concatenate(strong_preds), "mase", mase_scale=mase_scale)

    eval_toml = f"""schema_version = "1.0"
task_type = "forecasting"
primary_metric = "mase"
lower_is_better = true
mase_seasonality = 24

[baselines]
naive_score = {naive_mase:.6f}
strong_score = {strong_mase:.6f}

[rolling]
num_windows = 4
step_size = 24
horizon = 24
window_mode = "expanding"

[guards]
enable_canary_test = true
enable_determinism_check = true
determinism_atol = 1e-6
max_load_sec = 10.0
max_window_latency_sec = 5.0
"""
    (task_dir / "tests" / "gymts_eval.toml").write_text(eval_toml, encoding="utf-8")

    # Starter Naive model inside workspace_template
    starter_model = '''"""Starter seasonal-24 Naive baseline solution."""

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
        out = future_df[["series_id", "timestamp"]].copy()
        last_24 = history_df.sort_values("timestamp")["target"].iloc[-len(out):].to_numpy()
        out["y_pred"] = last_24
        return out
'''
    (ws_tpl / "model.py").write_text(starter_model, encoding="utf-8")

    task_toml = f"""schema_version = "1.4"
artifacts = ["/workspace/solution"]

[task]
name = "gymts/{task_id}"
description = "Multivariate 24h rolling-origin forecasting with known future covariates and strict anti-leakage verification."

[metadata]
author_name = "Jurmean"
difficulty = "medium"
category = "time-series-code"
tags = ["gymts:v1.0", "profile:ts-code", "tier:rl-fast", "domain:energy-forecasting"]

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
"""
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    instruction = """# Multivariate 24-Hour Rolling-Origin Forecasting (`ts-code`)

Develop and deliver an offline forecasting algorithm in `/workspace/solution/model.py` (with any trained weights/scalers stored in `/workspace/solution/artifacts/`).

## Available Data
- `/data/train.parquet`: `1200` hourly rows with columns `series_id`, `timestamp`, `target`, `past_cov_temp` (observed ONLY in history), and known future covariates (`future_cov_hour_sin`, `future_cov_hour_cos`, `future_cov_dow_sin`, `future_cov_is_event`).
- `/data/metadata.json`: Schema and horizon (`24` hours).

## Delivery Contract (`/workspace/solution/model.py`)
Export a class `TimeSeriesSolution` implementing `load(self, artifacts_dir: Path)` and `predict(self, history_df, future_df, metadata) -> pd.DataFrame` returning `[series_id, timestamp, y_pred]`.

## Strict Verifier Guards
Your delivered `/workspace/solution` is copied into a clean isolated verifier container and evaluated across `4` hidden rolling-origin 24h windows using an unprivileged worker:
1. **Determinism**: identical window inputs must yield identical predictions (`< 1e-6`).
2. **Causal Canary Test**: perturbing `future_df` covariates at $t > t_c$ MUST NOT alter predictions for $t \\le t_c$ (no global scaling or bidirectional rolling over `future_df`!).
3. **Dual-Baseline Reward**: scored via MASE normalized against seasonal-24 Naive (`0.15`) and a Strong engineering baseline (`0.75`); beating Strong climbs smoothly toward `1.0`.
"""
    (task_dir / "instruction.md").write_text(instruction.strip() + "\n", encoding="utf-8")

    env_df = f"""FROM {RUNTIME_IMAGE}

COPY data/ /data/
COPY workspace_template/ /workspace/
RUN chmod -R a-w /data && mkdir -p /workspace/solution/artifacts && chown -R agent:agent /workspace
WORKDIR /workspace
"""
    (task_dir / "environment" / "Dockerfile").write_text(env_df, encoding="utf-8")

    ver_df = f"""FROM {RUNTIME_IMAGE}
COPY . /tests/
RUN chmod +x /tests/test.sh && chmod -R 700 /tests
WORKDIR /
"""
    (task_dir / "tests" / "Dockerfile").write_text(ver_df, encoding="utf-8")

    test_sh = """#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
exec python3 -I -m gymts.verifiers.ts_code \\
    --solution-dir /workspace/solution \\
    --eval-toml /tests/gymts_eval.toml \\
    --private-data /tests/private_data \\
    --metadata /tests/metadata.json \\
    --out-dir /logs/verifier \\
    --worker-user evalworker
"""
    tsh = task_dir / "tests" / "test.sh"
    tsh.write_text(test_sh, encoding="utf-8")
    tsh.chmod(0o755)

    # Oracle: causal Ridge + LightGBM/rolling level residual model (strictly row-wise causal on future_df!)
    solve_sh = r"""#!/bin/bash
set -euo pipefail
cat > /workspace/solution/model.py << 'PYMODEL'
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from gymts.contracts import TimeSeriesSolution as BaseSolution


class TimeSeriesSolution(BaseSolution):
    def __init__(self) -> None:
        self.model = None
        self.ar_phi = 0.7

    @staticmethod
    def _exo(df: pd.DataFrame) -> np.ndarray:
        return df[
            ["future_cov_hour_sin", "future_cov_hour_cos", "future_cov_dow_sin", "future_cov_is_event"]
        ].to_numpy(dtype=float)

    def fit(self, train_df: pd.DataFrame, metadata: dict, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        df = train_df.sort_values("timestamp").reset_index(drop=True)
        # Consistent causal thermal level (rolling 24h mean of past_cov_temp, removes diurnal phase mismatch!)
        temp_lvl = df["past_cov_temp"].rolling(24, min_periods=1).mean().to_numpy(dtype=float)
        X = np.column_stack([self._exo(df), temp_lvl])
        y = df["target"].to_numpy(dtype=float)
        reg = Ridge(alpha=0.1).fit(X, y)
        resid = y - reg.predict(X)
        phi = float(np.dot(resid[:-1], resid[1:]) / max(np.dot(resid[:-1], resid[:-1]), 1e-6))
        phi = float(np.clip(phi, 0.0, 0.95))
        with (artifacts_dir / "state.pkl").open("wb") as f:
            pickle.dump({"reg": reg, "phi": phi}, f)

    def load(self, artifacts_dir: Path) -> None:
        with (artifacts_dir / "state.pkl").open("rb") as f:
            st = pickle.load(f)
        self.model = st["reg"]
        self.ar_phi = st["phi"]

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame | None, metadata: dict) -> pd.DataFrame:
        assert future_df is not None and self.model is not None
        h = history_df.sort_values("timestamp")
        f = future_df.sort_values("timestamp").copy()

        # Estimate persistent thermal level from last 24h mean temp + last-step AR residual
        last_temp = float(h["past_cov_temp"].iloc[-24:].mean())
        X_last = np.column_stack([self._exo(h.iloc[-1:]), np.array([last_temp])])
        last_resid = float(h["target"].iloc[-1] - self.model.predict(X_last)[0])

        # Strictly row-wise causal prediction on future_df (passes Causal Canary Test!)
        X_f = np.column_stack([self._exo(f), np.full(len(f), last_temp, dtype=float)])
        base_pred = self.model.predict(X_f)
        steps = np.arange(1, len(f) + 1, dtype=float)
        ar_decay = last_resid * (self.ar_phi ** steps)

        out = f[["series_id", "timestamp"]].copy()
        out["y_pred"] = base_pred + ar_decay
        return out
PYMODEL

python3 - << 'PYFIT'
import json
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0, "/workspace/solution")
from model import TimeSeriesSolution

df = pd.read_parquet("/data/train.parquet")
meta = json.loads(Path("/data/metadata.json").read_text())
TimeSeriesSolution().fit(df, meta, Path("/workspace/solution/artifacts"))
PYFIT
"""
    spath = sol_dir / "solve.sh"
    spath.write_text(solve_sh, encoding="utf-8")
    spath.chmod(0o755)

    provenance = {
        "schema_version": "1.0",
        "source": "synth_multivar_load_v1",
        "seed": seed,
        "rl_train_allowed": rl_train_allowed,
        "split": split,
        "license": "MIT",
        "files": {"train.parquet": _sha256_file(train_pq)},
    }
    (task_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return task_dir
