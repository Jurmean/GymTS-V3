"""Deterministic verifier for GymTS-QA (ts-qa) tasks.

Reads the agent-delivered structured JSON answer (e.g. /workspace/answer.json),
grades each question against /tests/qa_spec.json using exact, numeric_tolerance,
interval_iou, or set_f1 rules, and writes Harbor-compatible reward.{txt,json}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from gymts.reward import score_qa_question, write_harbor_reward


def evaluate_qa(answer_path: Path, spec_path: Path) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    questions: dict[str, dict[str, Any]] = spec["questions"]

    if not answer_path.is_file():
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": f"missing_answer_file:{answer_path}",
            "profile": "ts-qa",
            "per_question": {},
        }

    try:
        raw = json.loads(answer_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": f"invalid_json:{exc}",
            "profile": "ts-qa",
            "per_question": {},
        }

    if not isinstance(raw, dict):
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": "answer_root_must_be_json_object",
            "profile": "ts-qa",
            "per_question": {},
        }

    # Support either flat {"q1": ...} or nested {"answers": {"q1": ...}}
    answers_map = raw["answers"] if isinstance(raw.get("answers"), dict) else raw

    total_weight = 0.0
    weighted_sum = 0.0
    per_question: dict[str, Any] = {}

    for qid, qspec in questions.items():
        w = float(qspec.get("weight", 1.0))
        total_weight += w
        pred = answers_map.get(qid)
        score, detail = score_qa_question(pred, qspec)
        weighted_sum += w * score
        per_question[qid] = {
            "type": qspec["type"],
            "weight": w,
            "score": round(score, 6),
            "detail": detail,
            "predicted": pred,
        }

    final_reward = weighted_sum / total_weight if total_weight > 0 else 0.0
    evidence_plots = []
    plots_dir = answer_path.parent / "plots"
    if plots_dir.is_dir():
        evidence_plots = sorted(
            p.name for p in plots_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".svg", ".pdf"}
        )

    return {
        "reward": round(final_reward, 6),
        "status": "passed",
        "failure_reason": None,
        "profile": "ts-qa",
        "task_id": spec.get("task_id"),
        "num_questions": len(questions),
        "per_question": per_question,
        "artifacts_observed": {
            "answer_file": str(answer_path),
            "evidence_plots": evidence_plots,
            "has_evidence_notes": bool(raw.get("evidence") or raw.get("notes")),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GymTS ts-qa deterministic verifier")
    parser.add_argument("--answer", type=Path, default=Path("/workspace/answer.json"))
    parser.add_argument("--spec", type=Path, default=Path("/tests/qa_spec.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args(argv)

    result = evaluate_qa(args.answer, args.spec)
    write_harbor_reward(args.out_dir, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
