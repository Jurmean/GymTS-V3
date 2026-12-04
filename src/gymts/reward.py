"""Cross-task normalized RL rewards and Harbor verifier output writers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def compute_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
    mase_scale: float | None = None,
) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if metric == "mae":
        return float(np.mean(np.abs(y_true - y_pred)))
    if metric == "rmse":
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if metric == "mase":
        if mase_scale is None or mase_scale <= 0:
            raise ValueError("mase_scale must be positive for MASE")
        return float(np.mean(np.abs(y_true - y_pred)) / mase_scale)
    if metric == "smape":
        denom = np.abs(y_true) + np.abs(y_pred)
        denom = np.where(denom == 0, 1.0, denom)
        return float(np.mean(2.0 * np.abs(y_true - y_pred) / denom))
    if metric == "pr_auc":
        from sklearn.metrics import average_precision_score

        y_bin = (y_true > 0.5).astype(int)
        if len(np.unique(y_bin)) < 2:
            return 0.0
        return float(average_precision_score(y_bin, y_pred))
    raise ValueError(f"Unsupported metric: {metric}")


def compute_skill_score(
    agent_score: float,
    naive_score: float,
    strong_score: float,
    lower_is_better: bool = True,
) -> float:
    """Compute normalized skill score s relative to (naive, strong) anchors."""
    if not lower_is_better:
        agent_e = 1.0 - agent_score
        naive_e = 1.0 - naive_score
        strong_e = 1.0 - strong_score
    else:
        agent_e = agent_score
        naive_e = naive_score
        strong_e = strong_score

    gap = naive_e - strong_e
    if gap <= 0:
        raise ValueError(
            f"Invalid baselines: strong ({strong_score}) must beat naive ({naive_score})"
        )
    return float((naive_e - agent_e) / gap)


def map_skill_to_reward(skill_score: float) -> float:
    """Map unbounded skill score s to smooth bounded RL reward in (0.05, 1.0)."""
    if not math.isfinite(skill_score):
        return 0.0
    if skill_score <= 0.0:
        # Smooth cold-start gradient in (0.05, 0.15]
        return float(0.05 + 0.10 * math.exp(max(skill_score, -50.0)))
    if skill_score <= 1.0:
        # Linear progress from naive (0.15) to strong baseline (0.75)
        return float(0.15 + 0.60 * skill_score)
    # Smooth saturation above strong baseline (0.75, 1.0)
    return float(0.75 + 0.25 * math.tanh(0.8 * (skill_score - 1.0)))


def score_qa_question(pred: Any, spec: dict[str, Any]) -> tuple[float, str]:
    """Deterministically score a single ts-qa question into [0.0, 1.0]."""
    qtype = spec["type"]
    truth = spec["answer"]

    if pred is None:
        return 0.0, "missing_answer"

    if qtype == "exact":
        ok = str(pred).strip().lower() == str(truth).strip().lower()
        return (1.0 if ok else 0.0), ("exact_match" if ok else "mismatch")

    if qtype == "numeric_tolerance":
        try:
            pval = float(pred)
            tval = float(truth)
        except (TypeError, ValueError):
            return 0.0, "non_numeric"
        if not math.isfinite(pval):
            return 0.0, "non_finite"
        atol = float(spec.get("atol", 0.0))
        rtol = float(spec.get("rtol", 0.0))
        tol = max(atol, rtol * abs(tval))
        err = abs(pval - tval)
        if err <= tol:
            return 1.0, "within_tolerance"
        decay = float(spec.get("decay_scale", max(tol * 3.0, 1.0)))
        score = math.exp(-((err - tol) / decay))
        return float(max(0.0, min(1.0, score))), f"numeric_err={err:.4g}"

    if qtype == "interval_iou":
        if not (isinstance(pred, (list, tuple)) and len(pred) == 2):
            return 0.0, "invalid_interval_format"
        try:
            p0, p1 = float(pred[0]), float(pred[1])
            t0, t1 = float(truth[0]), float(truth[1])
        except (TypeError, ValueError):
            return 0.0, "non_numeric_interval"
        if p1 <= p0 or t1 <= t0:
            return 0.0, "degenerate_interval"
        inter = max(0.0, min(p1, t1) - max(p0, t0))
        union = max(p1, t1) - min(p0, t0)
        iou = inter / union if union > 0 else 0.0
        return float(iou), f"iou={iou:.4f}"

    if qtype == "set_f1":
        if not isinstance(pred, list):
            return 0.0, "invalid_set_format"
        pset = {str(x).strip().lower() for x in pred}
        tset = {str(x).strip().lower() for x in truth}
        if not pset and not tset:
            return 1.0, "empty_match"
        if not pset or not tset:
            return 0.0, "empty_set"
        inter = len(pset & tset)
        f1 = 2.0 * inter / (len(pset) + len(tset))
        return float(f1), f"f1={f1:.4f}"

    raise ValueError(f"Unsupported QA question type: {qtype}")


def write_harbor_reward(verifier_log_dir: Path, payload: dict[str, Any]) -> None:
    """Write Harbor 0.27+ compliant reward.txt, numeric reward.json, and rich diagnostics.json."""
    verifier_log_dir.mkdir(parents=True, exist_ok=True)
    reward = float(payload.get("reward", 0.0))
    reward = max(0.0, min(1.0, reward)) if math.isfinite(reward) else 0.0
    payload["reward"] = round(reward, 6)
    (verifier_log_dir / "reward.txt").write_text(f"{reward:.6f}\n", encoding="utf-8")

    # Harbor 0.27+ aggregates all reward.json keys across tasks into the job summary table;
    # keep reward.json as a clean single primary reward while full breakdowns live in diagnostics.json.
    numeric_rewards: dict[str, float] = {"reward": round(reward, 6)}

    (verifier_log_dir / "reward.json").write_text(
        json.dumps(numeric_rewards, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (verifier_log_dir / "diagnostics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
