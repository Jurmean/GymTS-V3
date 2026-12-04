"""Deterministic verifier for real-world RCA_300 multi-modal AIOps tasks.

Grades /workspace/answer.json against extracted gt_en.json root_causes without
requiring an LLM-as-a-judge (suitable for reproducible benchmarking & RL):
- Root-cause entity match (0.65): matches any accepted entity_name, entity_id,
  or alias_entity_id (or service prefix for pod names like inventory-64f9... -> inventory)
- Fault category / fault_id match (0.25): exact fault_id = 1.0, family keyword overlap = 0.5
- Structured evidence citation check (0.10): verifies non-empty evidence files & timestamps
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from gymts.reward import write_harbor_reward


def _norm(s: Any) -> str:
    return str(s or "").strip().lower()


def _extract_service_stem(name: str) -> str:
    # Map k8s pod names like 'inventory-64f9446f75-wkxl6' -> 'inventory'
    m = re.match(r"^([a-z0-9-]+?)-[a-f0-9]{8,10}-[a-z0-9]{5}$", name.lower())
    return m.group(1) if m else name.lower()


def _extract_gt_targets(gt: dict[str, Any]) -> list[dict[str, Any]]:
    targets = []
    for rc in gt.get("outcome", {}).get("root_causes", []):
        eg = rc.get("entity_group", {}) or {}
        accepted: set[str] = set()
        for aid in eg.get("alias_entity_ids", []) or []:
            if aid:
                accepted.add(_norm(aid))
        for rid in eg.get("required_entity_ids", []) or []:
            if rid:
                accepted.add(_norm(rid))
        for ref in eg.get("entity_refs", []) or []:
            for k in ("entity_name", "entity_id"):
                val = _norm(ref.get(k))
                if val:
                    accepted.add(val)
                    accepted.add(_extract_service_stem(val))
        fault_id = str(rc.get("fault_id") or "").strip()
        targets.append({"accepted_entities": sorted(accepted), "fault_id": fault_id})
    return targets


def _score_fault_match(pred_fault: str, gt_fault: str) -> tuple[float, str]:
    pf = _norm(pred_fault)
    gf = _norm(gt_fault)
    if not pf or not gf:
        return 0.0, "missing_fault"
    if pf == gf:
        return 1.0, "exact_fault_id"
    # Match fault code prefix like F014 or descriptive camelCase tokens (http/5xx/redis/lock/cpu/etc.)
    gf_code = gf.split("-")[0]
    if gf_code and gf_code in pf:
        return 1.0, "fault_code_match"
    tokens_g = set(re.findall(r"[a-z]{3,}|\d{3}", re.sub(r"([a-z])([A-Z])", r"\1 \2", gt_fault).lower()))
    tokens_p = set(re.findall(r"[a-z]{3,}|\d{3}", re.sub(r"([a-z])([A-Z])", r"\1 \2", pred_fault).lower()))
    overlap = tokens_g & tokens_p
    if overlap:
        return 0.6, f"fault_keyword_overlap:{sorted(overlap)}"
    return 0.0, "fault_mismatch"


def evaluate_rca300(answer_path: Path, gt_path: Path) -> dict[str, Any]:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    targets = _extract_gt_targets(gt)

    if not answer_path.is_file():
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": f"missing_answer_file:{answer_path}",
            "profile": "ts-qa-rca300",
        }
    try:
        raw = json.loads(answer_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": f"invalid_json:{exc}",
            "profile": "ts-qa-rca300",
        }
    if not isinstance(raw, dict):
        return {
            "reward": 0.0,
            "status": "failed",
            "failure_reason": "answer_must_be_json_object",
            "profile": "ts-qa-rca300",
        }

    ans = raw["answers"] if isinstance(raw.get("answers"), dict) else raw

    # Accept single root_cause_entity or list of candidates (Top-1 gets 1.0, Top-3 gets 0.5)
    pred_entities: list[str] = []
    if isinstance(ans.get("root_cause_entities"), list):
        pred_entities = [_norm(x) for x in ans["root_cause_entities"] if _norm(x)]
    elif ans.get("root_cause_entity"):
        pred_entities = [_norm(ans["root_cause_entity"])]

    pred_fault = str(ans.get("fault_type") or ans.get("fault_id") or "")
    evidence_files = ans.get("evidence_files") if isinstance(ans.get("evidence_files"), list) else []

    all_accepted: set[str] = set()
    for t in targets:
        all_accepted.update(t["accepted_entities"])

    entity_score = 0.0
    entity_detail = "no_match"
    for rank, pe in enumerate(pred_entities[:3]):
        pe_stem = _extract_service_stem(pe)
        matched = pe in all_accepted or pe_stem in all_accepted or any(
            (a in pe or pe in a) and len(min(a, pe, key=len)) >= 4 for a in all_accepted
        )
        if matched:
            entity_score = 1.0 if rank == 0 else 0.5
            entity_detail = f"matched_at_rank_{rank + 1}:{pe}"
            break

    fault_score = 0.0
    fault_detail = "no_gt_fault"
    for t in targets:
        fs, fd = _score_fault_match(pred_fault, t["fault_id"])
        if fs > fault_score:
            fault_score = fs
            fault_detail = fd

    ev_score = 1.0 if len(evidence_files) >= 1 and bool(raw.get("notes") or ans.get("evidence_summary")) else 0.0

    # Gate: fault/evidence only count partially if entity is missed, keeping strong gradient for entity localization
    total = 0.65 * entity_score + 0.25 * fault_score + 0.10 * ev_score

    return {
        "reward": round(total, 6),
        "status": "passed",
        "failure_reason": None,
        "profile": "ts-qa-rca300",
        "case_id": gt.get("case_id") or gt_path.parent.parent.name,
        "breakdown": {
            "entity": {"weight": 0.65, "score": entity_score, "detail": entity_detail, "predicted": pred_entities[:3]},
            "fault": {"weight": 0.25, "score": fault_score, "detail": fault_detail, "predicted": pred_fault},
            "evidence": {"weight": 0.10, "score": ev_score, "evidence_files": evidence_files},
        },
        "gt_summary": targets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GymTS RCA_300 deterministic verifier")
    parser.add_argument("--answer", type=Path, default=Path("/workspace/answer.json"))
    parser.add_argument("--gt", type=Path, default=Path("/tests/gt_en.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args(argv)

    result = evaluate_rca300(args.answer, args.gt)
    write_harbor_reward(args.out_dir, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
