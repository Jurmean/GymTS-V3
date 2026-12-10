"""Hardened verifier for GymTS ts-code tasks (Forecasting & Streaming Anomaly Detection).

Enforces:
1. Unprivileged subprocess isolation (agent code cannot access /tests or /logs/verifier)
2. Output contract, NaN/Inf, alignment, latency, memory & determinism checks
3. Multi-origin rolling-origin walk-forward evaluation (forecasting) or streaming scoring (anomaly_detection)
4. Causal canary perturbation test (catches global scaling / look-ahead leakage over future_df)
5. Dual-baseline smooth bounded RL reward output
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gymts.contracts import validate_forecast_output
from gymts.diagnostics import compute_anomaly_diagnostics, compute_forecast_diagnostics
from gymts.reward import (
    compute_metric,
    compute_skill_score,
    map_skill_to_reward,
    write_harbor_reward,
)


def _make_drop_privs_fn(username: str):
    if os.geteuid() != 0:
        return None
    try:
        pw = pwd.getpwnam(username)
    except KeyError:
        pw = pwd.getpwnam("nobody")

    def _drop():
        os.setgid(pw.pw_gid)
        os.setuid(pw.pw_uid)

    return _drop


def _run_worker(
    solution_dir: Path,
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    metadata: dict[str, Any],
    timeout_sec: float,
    worker_user: str = "evalworker",
) -> tuple[pd.DataFrame, dict[str, float]]:
    with tempfile.TemporaryDirectory(prefix="gymts_eval_") as tmp:
        tmp_dir = Path(tmp)
        os.chmod(tmp_dir, 0o777)
        sol_copy = tmp_dir / "solution"
        shutil.copytree(solution_dir, sol_copy)
        for item in [sol_copy, *sol_copy.rglob("*")]:
            os.chmod(item, 0o555 if item.is_dir() else 0o444)

        hist_p = tmp_dir / "history.parquet"
        fut_p = tmp_dir / "future.parquet"
        meta_p = tmp_dir / "metadata.json"
        out_p = tmp_dir / "pred.parquet"
        stats_p = tmp_dir / "stats.json"

        history_df.to_parquet(hist_p, index=False)
        future_df.to_parquet(fut_p, index=False)
        meta_p.write_text(json.dumps(metadata), encoding="utf-8")

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HOME": str(tmp_dir),
        }
        cmd = [
            sys.executable,
            "-I",
            "-m",
            "gymts.verifiers._worker",
            "--solution-dir",
            str(sol_copy),
            "--history",
            str(hist_p),
            "--future",
            str(fut_p),
            "--metadata",
            str(meta_p),
            "--output",
            str(out_p),
            "--stats",
            str(stats_p),
        ]
        proc = subprocess.run(
            cmd,
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            preexec_fn=_make_drop_privs_fn(worker_user),
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[-800:]
            raise RuntimeError(f"worker_failed(rc={proc.returncode}): {err}")
        pred_df = pd.read_parquet(out_p)
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
        return pred_df, stats


def evaluate_code_task(
    solution_dir: Path,
    eval_toml: Path,
    private_data_dir: Path,
    metadata_path: Path,
    worker_user: str = "evalworker",
) -> dict[str, Any]:
    cfg = tomllib.loads(eval_toml.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    task_type = str(cfg.get("task_type", metadata.get("task_type", "forecasting")))
    pred_col = "anomaly_score" if task_type == "anomaly_detection" else "y_pred"

    id_col = metadata.get("id_col", "series_id")
    time_col = metadata.get("time_col", "timestamp")
    target_col = metadata.get("target_cols", ["target"])[0]
    future_cov_cols = metadata.get("future_cov_cols", [])
    static_cov_cols = metadata.get("static_cov_cols", [])

    guards_cfg = cfg.get("guards", {})
    max_load_sec = float(guards_cfg.get("max_load_sec", 15.0))
    max_win_sec = float(guards_cfg.get("max_window_latency_sec", 10.0))
    det_atol = float(guards_cfg.get("determinism_atol", 1e-6))
    enable_det = bool(guards_cfg.get("enable_determinism_check", True))
    enable_canary = bool(guards_cfg.get("enable_canary_test", True))

    rolling_cfg = cfg["rolling"]
    num_windows = int(rolling_cfg["num_windows"])
    step_size = int(rolling_cfg["step_size"])
    horizon = int(rolling_cfg["horizon"])

    def _fail(reason: str, guards: dict[str, bool] | None = None) -> dict[str, Any]:
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": reason,
            "profile": "ts-code",
            "task_type": task_type,
            "guards": guards or {},
        }

    if not (solution_dir / "model.py").is_file():
        return _fail("missing_solution_model_py")

    hist_base = pd.read_parquet(private_data_dir / "history_context.parquet")
    priv_test = pd.read_parquet(private_data_dir / "private_test.parquet")
    hist_base[time_col] = pd.to_datetime(hist_base[time_col])
    priv_test[time_col] = pd.to_datetime(priv_test[time_col])

    full_df = pd.concat([hist_base, priv_test], ignore_index=True)
    full_df = full_df.sort_values([id_col, time_col]).reset_index(drop=True)

    unique_times = np.sort(priv_test[time_col].unique())
    future_allowed_cols = [id_col, time_col, *future_cov_cols, *static_cov_cols]
    future_allowed_cols = [c for c in future_allowed_cols if c in full_df.columns]

    # Compute fixed MASE scale solely from history_context when needed
    seasonality = int(cfg.get("mase_seasonality", 24))
    hist_sorted = hist_base.sort_values([id_col, time_col])
    diffs = []
    for _, grp in hist_sorted.groupby(id_col, sort=False):
        vals = grp[target_col].to_numpy(dtype=float)
        if len(vals) > seasonality:
            diffs.append(np.abs(vals[seasonality:] - vals[:-seasonality]))
    mase_scale = float(np.mean(np.concatenate(diffs))) if diffs else 1.0

    guards = {
        "contract_passed": False,
        "determinism_passed": not enable_det,
        "canary_passed": not enable_canary,
        "latency_passed": True,
    }
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    window_records: list[dict[str, Any]] = []
    load_secs: list[float] = []
    pred_secs: list[float] = []
    peak_mems: list[float] = []
    first_window_pair: tuple[pd.DataFrame, pd.DataFrame, np.ndarray] | None = None

    worker_timeout = max(max_load_sec + max_win_sec + 5.0, 20.0)

    try:
        for k in range(num_windows):
            start_idx = k * step_size
            end_idx = start_idx + horizon
            if end_idx > len(unique_times):
                break
            win_times = unique_times[start_idx:end_idx]
            cutoff = win_times[0]

            if task_type == "anomaly_detection":
                # Strip label target from history_df as well; pass clean normal history + unlabeled test stream
                history_df = hist_base.drop(columns=[target_col], errors="ignore").copy()
                truth_df = priv_test[priv_test[time_col].isin(win_times)].sort_values([id_col, time_col]).copy()
            else:
                history_df = full_df[full_df[time_col] < cutoff].copy()
                truth_df = full_df[full_df[time_col].isin(win_times)].sort_values([id_col, time_col]).copy()

            future_df = truth_df[future_allowed_cols].copy()

            raw_pred, stats = _run_worker(
                solution_dir, history_df, future_df, metadata, worker_timeout, worker_user
            )
            aligned = validate_forecast_output(
                raw_pred, truth_df[[id_col, time_col]], id_col, time_col, pred_col=pred_col
            )
            guards["contract_passed"] = True

            load_secs.append(stats["load_sec"])
            pred_secs.append(stats["predict_sec"])
            peak_mems.append(stats["peak_memory_mb"])
            if stats["load_sec"] > max_load_sec or stats["predict_sec"] > max_win_sec:
                guards["latency_passed"] = False
                return _fail("latency_budget_exceeded", guards)

            y_pred = aligned[pred_col].to_numpy(dtype=float)
            y_true = truth_df[target_col].to_numpy(dtype=float)
            all_true.append(y_true)
            all_pred.append(y_pred)
            window_records.append(
                {
                    "window": k,
                    "series_id": truth_df[id_col].to_numpy(),
                    "timestamp": truth_df[time_col].to_numpy(),
                    "y_true": y_true,
                    "y_pred": y_pred,
                }
            )

            if first_window_pair is None:
                first_window_pair = (history_df, future_df, y_pred)

        if not all_pred or first_window_pair is None:
            return _fail("no_evaluation_windows_executed", guards)

        # Stage: Determinism check
        if enable_det:
            h0, f0, p0 = first_window_pair
            raw_pred2, _ = _run_worker(solution_dir, h0, f0, metadata, worker_timeout, worker_user)
            aligned2 = validate_forecast_output(
                raw_pred2, f0[[id_col, time_col]], id_col, time_col, pred_col=pred_col
            )
            diff = float(np.max(np.abs(aligned2[pred_col].to_numpy(dtype=float) - p0)))
            if diff > det_atol:
                return _fail(f"non_deterministic_output(max_diff={diff:.3e})", guards)
            guards["determinism_passed"] = True

        # Stage: Causal canary perturbation test on future_df
        if enable_canary and future_cov_cols:
            h0, f0, p0 = first_window_pair
            f_times = np.sort(f0[time_col].unique())
            if len(f_times) >= 4:
                tc = f_times[len(f_times) // 2]
                f_perturbed = f0.copy()
                tail_mask = f_perturbed[time_col] > tc
                for col in future_cov_cols:
                    if col in f_perturbed.columns and pd.api.types.is_numeric_dtype(f_perturbed[col]):
                        f_perturbed.loc[tail_mask, col] = f_perturbed.loc[tail_mask, col] * 100.0 + 999.0
                raw_pert, _ = _run_worker(
                    solution_dir, h0, f_perturbed, metadata, worker_timeout, worker_user
                )
                aligned_pert = validate_forecast_output(
                    raw_pert, f0[[id_col, time_col]], id_col, time_col, pred_col=pred_col
                )
                prefix_mask = (f0[time_col] <= tc).to_numpy()
                canary_diff = float(
                    np.max(np.abs(aligned_pert[pred_col].to_numpy(dtype=float)[prefix_mask] - p0[prefix_mask]))
                )
                if canary_diff > det_atol:
                    return _fail(f"causal_leakage_detected(prefix_diff={canary_diff:.3e})", guards)
            guards["canary_passed"] = True

    except Exception as exc:
        return _fail(str(exc), guards)

    y_true_cat = np.concatenate(all_true)
    y_pred_cat = np.concatenate(all_pred)
    primary_metric = cfg["primary_metric"]
    raw_score = compute_metric(y_true_cat, y_pred_cat, primary_metric, mase_scale=mase_scale)
    naive_score = float(cfg["baselines"]["naive_score"])
    strong_score = float(cfg["baselines"]["strong_score"])
    lower_is_better = bool(cfg.get("lower_is_better", True))

    skill = compute_skill_score(raw_score, naive_score, strong_score, lower_is_better=lower_is_better)
    reward = map_skill_to_reward(skill)

    if task_type == "anomaly_detection":
        ts_diag = compute_anomaly_diagnostics(y_true_cat, y_pred_cat)
    else:
        ts_diag = compute_forecast_diagnostics(
            window_records,
            primary_metric=primary_metric,
            mase_scale=mase_scale,
            seasonality=seasonality,
        )

    return {
        "reward": round(reward, 6),
        "status": "passed",
        "failure_reason": None,
        "profile": "ts-code",
        "task_type": task_type,
        "primary_metric": primary_metric,
        "raw_score": round(raw_score, 6),
        "naive_score": naive_score,
        "strong_score": strong_score,
        "skill_score": round(skill, 6),
        "num_windows": len(all_pred),
        "guards": guards,
        "ts_diagnostics": ts_diag,
        "perf": {
            "avg_load_sec": round(float(np.mean(load_secs)), 4),
            "avg_window_latency_sec": round(float(np.mean(pred_secs)), 4),
            "peak_memory_mb": round(float(np.max(peak_mems)), 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GymTS ts-code hardened verifier")
    parser.add_argument("--solution-dir", type=Path, default=Path("/workspace/solution"))
    parser.add_argument("--eval-toml", type=Path, default=Path("/tests/gymts_eval.toml"))
    parser.add_argument("--private-data", type=Path, default=Path("/tests/private_data"))
    parser.add_argument("--metadata", type=Path, default=Path("/tests/metadata.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/logs/verifier"))
    parser.add_argument("--worker-user", type=str, default="evalworker")
    args = parser.parse_args(argv)

    result = evaluate_code_task(
        args.solution_dir, args.eval_toml, args.private_data, args.metadata, args.worker_user
    )
    write_harbor_reward(args.out_dir, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
