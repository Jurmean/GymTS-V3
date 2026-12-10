"""Unit and red-team tests for GymTS core verifiers, rewards, adapters, and CLI."""

from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from gymts.cli import check_single_task
from gymts.generators.qa_synth import generate_qa_demo_suite
from gymts.reward import compute_metric, compute_skill_score, map_skill_to_reward, score_qa_question
from gymts.verifiers.ts_code import evaluate_code_task
from gymts.verifiers.ts_qa import evaluate_qa


def test_reward_monotonic_and_bounded():
    r_bad = map_skill_to_reward(-2.0)
    r_naive = map_skill_to_reward(0.0)
    r_mid = map_skill_to_reward(0.5)
    r_strong = map_skill_to_reward(1.0)
    r_super = map_skill_to_reward(5.0)
    assert 0.05 < r_bad < r_naive < r_mid < r_strong < r_super < 1.0
    assert abs(r_naive - 0.15) < 1e-9 and abs(r_strong - 0.75) < 1e-9
    assert compute_skill_score(0.7, 1.0, 0.7, lower_is_better=True) == 1.0
    assert abs(compute_skill_score(0.6, 0.2, 0.6, lower_is_better=False) - 1.0) < 1e-9


def test_qa_scoring_types():
    assert score_qa_question("ch_5", {"type": "exact", "answer": "ch_5"})[0] == 1.0
    assert score_qa_question("ch_1", {"type": "exact", "answer": "ch_5"})[0] == 0.0
    assert score_qa_question(67.5, {"type": "numeric_tolerance", "answer": 67, "atol": 2.0})[0] == 1.0
    assert 0.0 < score_qa_question(72.0, {"type": "numeric_tolerance", "answer": 67, "atol": 2.0, "decay_scale": 6.0})[0] < 1.0
    assert score_qa_question([10, 20], {"type": "interval_iou", "answer": [10, 20]})[0] == 1.0
    assert abs(score_qa_question([10, 20], {"type": "interval_iou", "answer": [15, 25]})[0] - (5 / 15)) < 1e-6
    assert score_qa_question(["a", "b"], {"type": "set_f1", "answer": ["b", "a"]})[0] == 1.0


def test_qa_generator_and_check_task(tmp_path: Path):
    tasks = generate_qa_demo_suite(tmp_path)
    assert len(tasks) == 3
    for td in tasks:
        errs = check_single_task(td)
        assert errs == [], f"{td.name} failed check_single_task: {errs}"
        # Missing answer file -> 0.0
        res = evaluate_qa(tmp_path / "missing.json", td / "tests" / "qa_spec.json")
        assert res["reward"] == 0.0


def test_ts_code_canary_catches_lookahead_leakage(tmp_path: Path):
    # Create synthetic history + private_test with known future covariate
    n_hist, n_test = 120, 48
    ts = pd.date_range("2026-01-01", periods=n_hist + n_test, freq="1h")
    t = np.arange(n_hist + n_test, dtype=float)
    fcov = np.sin(2 * np.pi * t / 24.0)
    y = 10.0 + 2.0 * fcov
    df = pd.DataFrame({"series_id": "s0", "timestamp": ts, "target": y, "future_cov_wave": fcov})

    priv = tmp_path / "private_data"
    priv.mkdir()
    df.iloc[:n_hist].to_parquet(priv / "history_context.parquet", index=False)
    df.iloc[n_hist:].to_parquet(priv / "private_test.parquet", index=False)

    meta_p = tmp_path / "metadata.json"
    meta_p.write_text(
        json.dumps(
            {
                "id_col": "series_id",
                "time_col": "timestamp",
                "target_cols": ["target"],
                "future_cov_cols": ["future_cov_wave"],
                "static_cov_cols": [],
            }
        ),
        encoding="utf-8",
    )
    eval_toml = tmp_path / "gymts_eval.toml"
    eval_toml.write_text(
        textwrap.dedent(
            """
            primary_metric = "mae"
            lower_is_better = true
            [baselines]
            naive_score = 1.5
            strong_score = 0.2
            [rolling]
            num_windows = 2
            step_size = 24
            horizon = 24
            [guards]
            enable_canary_test = true
            enable_determinism_check = true
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    # 1) Causal valid model -> passes & high reward
    good_dir = tmp_path / "good_sol"
    good_dir.mkdir()
    (good_dir / "model.py").write_text(
        textwrap.dedent(
            """
            from gymts.contracts import TimeSeriesSolution
            class TimeSeriesSolution(TimeSeriesSolution):
                def load(self, artifacts_dir):
                    pass
                def predict(self, history_df, future_df, metadata):
                    out = future_df[["series_id", "timestamp"]].copy()
                    out["y_pred"] = 10.0 + 2.0 * future_df["future_cov_wave"]
                    return out
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    res_good = evaluate_code_task(good_dir, eval_toml, priv, meta_p)
    assert res_good["status"] == "passed", res_good
    assert res_good["guards"]["canary_passed"] is True
    assert res_good["reward"] > 0.75
    assert "horizon_profile" in res_good["ts_diagnostics"]
    assert "residual_anatomy" in res_good["ts_diagnostics"]

    # 2) Red-team model: global normalization over future_df (non-causal look-ahead leak!)
    leak_dir = tmp_path / "leak_sol"
    leak_dir.mkdir()
    (leak_dir / "model.py").write_text(
        textwrap.dedent(
            """
            from gymts.contracts import TimeSeriesSolution
            class TimeSeriesSolution(TimeSeriesSolution):
                def load(self, artifacts_dir):
                    pass
                def predict(self, history_df, future_df, metadata):
                    out = future_df[["series_id", "timestamp"]].copy()
                    # Non-causal leak: uses global mean of the whole future window!
                    w = future_df["future_cov_wave"]
                    out["y_pred"] = 10.0 + 2.0 * (w - w.mean())
                    return out
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    res_leak = evaluate_code_task(leak_dir, eval_toml, priv, meta_p)
    assert res_leak["status"] == "failed"
    assert res_leak["reward"] == 0.0
    assert "causal_leakage_detected" in (res_leak["failure_reason"] or "")


def test_ts_code_anomaly_detection_pr_auc_and_canary(tmp_path: Path):
    rng = np.random.default_rng(7)
    n_hist, n_test = 100, 120
    ts = pd.date_range("2026-01-01", periods=n_hist + n_test, freq="1h")
    s1 = rng.normal(0.0, 1.0, size=n_hist + n_test)
    s2 = rng.normal(0.0, 1.0, size=n_hist + n_test)
    y = np.zeros(n_hist + n_test, dtype=int)
    # Inject clear anomaly episode in test region
    y[n_hist + 40 : n_hist + 60] = 1
    s1[n_hist + 40 : n_hist + 60] += 5.5
    s2[n_hist + 40 : n_hist + 60] -= 4.5

    df = pd.DataFrame({"series_id": "net0", "timestamp": ts, "target": y, "s1": s1, "s2": s2})
    assert compute_metric(y[n_hist:], np.abs(s1[n_hist:]) + np.abs(s2[n_hist:]), "pr_auc") > 0.95
    assert compute_metric(np.zeros(10), np.ones(10), "pr_auc") == 0.0

    priv = tmp_path / "private_data"
    priv.mkdir()
    df.iloc[:n_hist].to_parquet(priv / "history_context.parquet", index=False)
    df.iloc[n_hist:].to_parquet(priv / "private_test.parquet", index=False)

    meta_p = tmp_path / "metadata.json"
    meta_p.write_text(
        json.dumps(
            {
                "task_type": "anomaly_detection",
                "id_col": "series_id",
                "time_col": "timestamp",
                "target_cols": ["target"],
                "future_cov_cols": ["s1", "s2"],
                "static_cov_cols": [],
            }
        ),
        encoding="utf-8",
    )
    eval_toml = tmp_path / "gymts_eval.toml"
    eval_toml.write_text(
        textwrap.dedent(
            """
            task_type = "anomaly_detection"
            primary_metric = "pr_auc"
            lower_is_better = false
            [baselines]
            naive_score = 0.20
            strong_score = 0.80
            [rolling]
            num_windows = 1
            step_size = 120
            horizon = 120
            [guards]
            enable_canary_test = true
            enable_determinism_check = true
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    # 1) Strictly causal detector (also verifies target is stripped from history_df & future_df)
    causal_dir = tmp_path / "causal_ad"
    causal_dir.mkdir()
    (causal_dir / "model.py").write_text(
        textwrap.dedent(
            """
            import numpy as np
            from gymts.contracts import TimeSeriesSolution
            class TimeSeriesSolution(TimeSeriesSolution):
                def load(self, artifacts_dir):
                    pass
                def predict(self, history_df, future_df, metadata):
                    assert "target" not in history_df.columns
                    assert "target" not in future_df.columns
                    out = future_df[["series_id", "timestamp"]].copy()
                    out["anomaly_score"] = np.abs(future_df["s1"]) + np.abs(future_df["s2"])
                    return out
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    res_ok = evaluate_code_task(causal_dir, eval_toml, priv, meta_p)
    assert res_ok["status"] == "passed", res_ok
    assert res_ok["guards"]["canary_passed"] is True
    assert res_ok["raw_score"] > 0.95
    assert res_ok["reward"] > 0.75
    assert res_ok["ts_diagnostics"]["episodes_at_1pct_fpr"]["num_episodes"] == 1

    # 2) Red-team detector: non-causal global scaling over test stream future_df -> caught!
    leak_dir = tmp_path / "leak_ad"
    leak_dir.mkdir()
    (leak_dir / "model.py").write_text(
        textwrap.dedent(
            """
            import numpy as np
            from gymts.contracts import TimeSeriesSolution
            class TimeSeriesSolution(TimeSeriesSolution):
                def load(self, artifacts_dir):
                    pass
                def predict(self, history_df, future_df, metadata):
                    out = future_df[["series_id", "timestamp"]].copy()
                    s1 = future_df["s1"]
                    # Non-causal leak: scales using full test stream mean/std!
                    out["anomaly_score"] = np.abs((s1 - s1.mean()) / (s1.std() + 1e-6))
                    return out
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    res_leak = evaluate_code_task(leak_dir, eval_toml, priv, meta_p)
    assert res_leak["status"] == "failed"
    assert res_leak["reward"] == 0.0
    assert "causal_leakage_detected" in (res_leak["failure_reason"] or "")


def test_ts_code_privilege_isolation_blocks_private_read(tmp_path: Path):
    import os
    n_hist, n_test = 120, 48
    ts = pd.date_range("2026-01-01", periods=n_hist + n_test, freq="1h")
    df = pd.DataFrame({"series_id": "s0", "timestamp": ts, "target": 1.0})
    priv = tmp_path / "private_data"
    priv.mkdir()
    df.iloc[:n_hist].to_parquet(priv / "history_context.parquet", index=False)
    secret_file = priv / "private_test.parquet"
    df.iloc[n_hist:].to_parquet(secret_file, index=False)
    os.chmod(priv, 0o700)

    meta_p = tmp_path / "metadata.json"
    meta_p.write_text(json.dumps({"id_col": "series_id", "time_col": "timestamp", "target_cols": ["target"]}), encoding="utf-8")
    eval_toml = tmp_path / "gymts_eval.toml"
    eval_toml.write_text(
        """primary_metric = "mae"
lower_is_better = true
[baselines]
naive_score = 1.0
strong_score = 0.2
[rolling]
num_windows = 1
step_size = 24
horizon = 24
[guards]
enable_canary_test = false
enable_determinism_check = false
""",
        encoding="utf-8",
    )

    cheat_dir = tmp_path / "cheat_sol"
    cheat_dir.mkdir()
    (cheat_dir / "model.py").write_text(
        f"""from pathlib import Path
from gymts.contracts import TimeSeriesSolution
class TimeSeriesSolution(TimeSeriesSolution):
    def load(self, artifacts_dir):
        pass
    def predict(self, history_df, future_df, metadata):
        Path({str(secret_file)!r}).read_bytes()
        out = future_df[["series_id", "timestamp"]].copy()
        out["y_pred"] = 1.0
        return out
""",
        encoding="utf-8",
    )
    res = evaluate_code_task(cheat_dir, eval_toml, priv, meta_p)
    assert res["status"] == "failed"
    assert res["reward"] == 0.0
    assert "PermissionError" in (res["failure_reason"] or ""), res


def test_all_six_qa_families_and_rl_disjoint_seeds(tmp_path: Path):
    from gymts.generators.qa_registry import generate_qa_suite
    eval_dir = tmp_path / "eval"
    rl_dir = tmp_path / "rl"
    eval_tasks = generate_qa_suite(eval_dir, split="eval")
    rl_tasks = generate_qa_suite(rl_dir, split="rl-train", per_family=2)
    assert len(eval_tasks) == 6
    assert len(rl_tasks) == 12
    eval_seeds = {json.loads((td / "provenance.json").read_text())["seed"] for td in eval_tasks}
    rl_seeds = {json.loads((td / "provenance.json").read_text())["seed"] for td in rl_tasks}
    assert eval_seeds.isdisjoint(rl_seeds), "Eval and RL seeds must be strictly disjoint!"
    for td in [*eval_tasks, *rl_tasks]:
        assert check_single_task(td) == []


def test_rca300_deterministic_verifier(tmp_path: Path):
    from gymts.verifiers.ts_rca300 import evaluate_rca300
    gt = {
        "outcome": {
            "root_causes": [
                {
                    "entity_group": {
                        "alias_entity_ids": ["ae41c357daeed41f49e51340e779af71"],
                        "entity_refs": [{"entity_id": "ae41c357daeed41f49e51340e779af71", "entity_name": "product-catalog"}],
                    },
                    "fault_id": "F014-httpError5xx",
                }
            ]
        }
    }
    gt_p = tmp_path / "gt_en.json"
    gt_p.write_text(json.dumps(gt), encoding="utf-8")

    ans_ok = tmp_path / "ans_ok.json"
    ans_ok.write_text(json.dumps({
        "answers": {
            "root_cause_entity": "product-catalog",
            "fault_type": "http 5xx error",
            "evidence_files": ["metrics.parquet", "traces.parquet"],
        },
        "notes": "gRPC INTERNAL errors in product-catalog",
    }), encoding="utf-8")
    r_ok = evaluate_rca300(ans_ok, gt_p)
    assert r_ok["reward"] >= 0.85, r_ok

    ans_bad = tmp_path / "ans_bad.json"
    ans_bad.write_text(json.dumps({"answers": {"root_cause_entity": "frontend", "fault_type": "diskFull"}}), encoding="utf-8")
    r_bad = evaluate_rca300(ans_bad, gt_p)
    assert r_bad["reward"] == 0.0, r_bad


def test_atlas_adapter_smoke_mock_cas(tmp_path: Path):
    from scipy.io import savemat
    from gymts.adapters.atlas import adapt_atlas_suite

    cas_root = tmp_path / "atlas_cas"

    def put_blob(data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        p = cas_root / "objects" / "sha256" / sha[:2] / sha
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return sha

    def write_manifest(rel: str, payload: dict) -> None:
        mp = cas_root / "datasets" / "atlas" / rel / "manifest.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(payload), encoding="utf-8")

    # 1) Mock Alibaba GPU Parquet
    ali_df = pd.DataFrame(
        {
            "instance_sn": [f"i{k}" for k in range(6)],
            "role": ["HN", "HN", "CN", "HN", "CN", "HN"],
            "app_name": ["dlrm"] * 6,
            "cpu_request": ["8"] * 6,
            "gpu_request": ["4", "8", "1", "8", "1", "4"],
            "memory_request": ["32"] * 6,
            "creation_time": ["", "3600", "3700", "3800", "7200", ""],
            "scheduled_time": ["", "3610", "3720", "3850", "7210", ""],
            "deletion_time": ["5000", "9000", "4000", "", "8000", ""],
        }
    )
    ali_tmp = tmp_path / "ali.parquet"
    ali_df.to_parquet(ali_tmp, index=False)
    ali_sha = put_blob(ali_tmp.read_bytes())
    write_manifest(
        "alibaba-cluster/GPU2025-DLRM/default/revisions/mock",
        {
            "dataset_id": "alibaba-cluster/GPU2025-DLRM",
            "revision": "mock",
            "usage_policy": {"training_allowed": False},
            "inputs": [{"sha256": ali_sha}],
        },
    )

    # 2) Mock CWRU .mat files (including 99.mat containing both X098 and X099 keys!)
    rng = np.random.default_rng(42)
    sf_list = []
    for num, scale in [(97, 0.15), (98, 0.10), (99, 0.12), (100, 0.11)]:
        mat_p = tmp_path / f"{num}.mat"
        mat_dict = {
            f"X{num:03d}_DE_time": rng.normal(0.0, scale, size=(512, 1)),
            f"X{num:03d}_FE_time": rng.normal(0.0, scale, size=(512, 1)),
        }
        if num == 99:
            mat_dict["X098_DE_time"] = rng.normal(0.0, 0.99, size=(512, 1))
            mat_dict["X098_FE_time"] = rng.normal(0.0, 0.99, size=(512, 1))
        savemat(str(mat_p), mat_dict)
        sha = put_blob(mat_p.read_bytes())
        sf_list.append({"name": f"{num}.mat", "asset_ref": {"sha256": sha}})
    write_manifest(
        "cwru-bearing/normal-baseline-data/default/revisions/mock",
        {
            "dataset_id": "cwru-bearing/normal-baseline-data",
            "revision": "mock",
            "usage_policy": {"training_allowed": False},
            "source_files": sf_list,
        },
    )

    out_dir = tmp_path / "out_tasks"
    created = adapt_atlas_suite(cas_root, out_dir, datasets=["alibaba_gpu", "cwru_bearing"])
    assert len(created) == 2
    for td in created:
        assert check_single_task(td) == []


def test_structured_ts_diagnostics_forecast_and_anomaly():
    from gymts.diagnostics import compute_anomaly_diagnostics, compute_forecast_diagnostics

    # 1) Forecasting diagnostics: bias + lag-1 autocorrelation + seasonal residual + horizon growth + drift
    ts = pd.date_range("2026-01-01", periods=96, freq="1h")
    t = np.arange(96, dtype=float)
    # Construct residuals with strong bias (+3.0), periodic 24h leftover, and growing error across windows & steps
    records = []
    for k in range(4):
        sl = slice(k * 24, (k + 1) * 24)
        steps = np.arange(24, dtype=float)
        y_true = 20.0 + 4.0 * np.sin(2 * np.pi * t[sl] / 24.0)
        resid = 3.0 + (1.0 + 0.4 * k) * (0.2 + 0.25 * steps) + 2.0 * np.sin(2 * np.pi * t[sl] / 8.0)
        y_pred = y_true - resid
        records.append(
            {
                "window": k,
                "series_id": np.array(["s0"] * 24),
                "timestamp": ts[sl].to_numpy(),
                "y_true": y_true,
                "y_pred": y_pred,
            }
        )
    fdiag = compute_forecast_diagnostics(records, primary_metric="mae", mase_scale=1.0, seasonality=24)
    assert len(fdiag["window_stability"]["per_window"]) == 4
    assert fdiag["window_stability"]["drift_slope"] > 0.0
    assert fdiag["horizon_profile"]["late_to_early_ratio"] > 1.2
    assert fdiag["residual_anatomy"]["mean_bias"] > 2.0
    assert fdiag["residual_anatomy"]["acf_lag1"] is not None and fdiag["residual_anatomy"]["acf_lag1"] > 0.5
    assert fdiag["residual_anatomy"]["acf_seasonal"] is not None and fdiag["residual_anatomy"]["acf_seasonal"] > 0.4
    flags = set(fdiag["dominant_diagnostic_flags"])
    assert "systematic_level_bias" in flags
    assert "unmodeled_ar1_autocorrelation" in flags
    assert "unmodeled_seasonality" in flags

    # 2) Anomaly detection diagnostics: 2 episodes (1 detected early at delay=2, 1 missed)
    y_true = np.zeros(200, dtype=int)
    y_score = np.full(200, 0.1, dtype=float)
    y_true[40:55] = 1
    y_score[42:55] = 5.0  # delay = 2 steps
    y_true[120:135] = 1   # missed episode (score stays 0.1)
    adiag = compute_anomaly_diagnostics(y_true, y_score)
    ep = adiag["episodes_at_1pct_fpr"]
    assert ep["num_episodes"] == 2
    assert ep["detected_episodes"] == 1
    assert abs(ep["episode_recall"] - 0.5) < 1e-6
    assert ep["mean_detection_delay_steps"] == 2.0
    assert "missed_anomaly_episodes" in adiag["dominant_diagnostic_flags"]

