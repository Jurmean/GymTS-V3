"""Deterministic verifier for GymTS-Interact (RCA / exploration) tasks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from gymts.reward import score_qa_question, write_harbor_reward


def evaluate_rca(report_path: Path, truth_path: Path, audit_log: Path | None = None) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    if not report_path.is_file():
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": f"missing_report:{report_path}",
            "profile": "ts-interactive",
        }
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": f"invalid_json:{exc}",
            "profile": "ts-interactive",
        }

    # Weighted rubric: root_service (0.45), fault_type (0.20), incident_interval (0.20), affected_services (0.15)
    checks = {
        "root_service": (report.get("root_service"), {"type": "exact", "answer": truth["root_service"]}, 0.45),
        "fault_type": (report.get("fault_type"), {"type": "exact", "answer": truth["fault_type"]}, 0.20),
        "incident_interval": (
            report.get("incident_interval"),
            {"type": "interval_iou", "answer": truth["incident_interval"]},
            0.20,
        ),
        "affected_services": (
            report.get("affected_services"),
            {"type": "set_f1", "answer": truth["affected_services"]},
            0.15,
        ),
    }

    total = 0.0
    breakdown: dict[str, Any] = {}
    for key, (pred, spec, weight) in checks.items():
        s, detail = score_qa_question(pred, spec)
        total += weight * s
        breakdown[key] = {"weight": weight, "score": round(s, 6), "detail": detail, "predicted": pred}

    queries_logged = 0
    if audit_log and audit_log.is_file():
        queries_logged = sum(1 for line in audit_log.read_text(encoding="utf-8").splitlines() if line.strip())

    return {
        "reward": round(total, 6),
        "status": "passed",
        "failure_reason": None,
        "profile": "ts-interactive",
        "breakdown": breakdown,
        "sidecar_queries_logged": queries_logged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GymTS ts-interactive RCA verifier")
    parser.add_argument("--report", type=Path, default=Path("/workspace/report.json"))
    parser.add_argument("--truth", type=Path, default=Path("/tests/ground_truth.json"))
    parser.add_argument("--audit-log", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args(argv)

    result = evaluate_rca(args.report, args.truth, args.audit_log)
    write_harbor_reward(args.out_dir, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
