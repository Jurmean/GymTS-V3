"""Unit and red-team tests for GymTS core verifiers, rewards, and CLI."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from gymts.cli import check_single_task
from gymts.generators.qa_synth import generate_qa_demo_suite
from gymts.reward import compute_skill_score, map_skill_to_reward, score_qa_question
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
