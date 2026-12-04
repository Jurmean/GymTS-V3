"""Adapter converting local RCA_300 incident archives (tXXX.zip) into native Harbor 1.4 tasks.

Keeps large multi-modal observability archives (metrics/logs/traces/alerts/events/profiling/topology)
out of Git while enabling deterministic Harbor evaluation and RL training over all 281+ real cases.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from gymts.generators.qa_synth import RUNTIME_IMAGE
from gymts.verifiers.ts_rca300 import _extract_gt_targets


def adapt_rca300_case(zip_path: Path, out_root: Path, rl_train_allowed: bool = False) -> Path:
    case_id = zip_path.stem  # e.g. t309
    task_id = f"rca300_{case_id}"
    task_dir = out_root / task_id
    env_data = task_dir / "environment" / "data"
    tests_dir = task_dir / "tests"
    sol_dir = task_dir / "solution"
    for d in (env_data, tests_dir, sol_dir):
        d.mkdir(parents=True, exist_ok=True)

    task_json: dict = {}
    gt_json: dict = {}

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        # Extract ONLY case observation files into environment/data/ (NEVER gt/!)
        for name in names:
            if name.startswith(f"cases/{case_id}/") and not name.endswith("/"):
                rel = Path(name).name
                (env_data / rel).write_bytes(z.read(name))
                if rel == "task_en.json":
                    task_json = json.loads(z.read(name).decode("utf-8"))
                elif rel == "task.json" and not task_json:
                    task_json = json.loads(z.read(name).decode("utf-8"))
            elif name.startswith(f"gt/{case_id}/") and name.endswith("gt_en.json"):
                gt_json = json.loads(z.read(name).decode("utf-8"))
            elif name.startswith(f"gt/{case_id}/") and name.endswith("gt.json") and not gt_json:
                gt_json = json.loads(z.read(name).decode("utf-8"))

    if not task_json or not gt_json:
        raise ValueError(f"{zip_path} missing task_en.json or gt_en.json")

    (tests_dir / "gt_en.json").write_text(json.dumps(gt_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    targets = _extract_gt_targets(gt_json)
    primary_entity = targets[0]["accepted_entities"][0] if targets and targets[0]["accepted_entities"] else ""
    primary_fault = targets[0]["fault_id"] if targets else ""

    prompt_text = task_json.get("prompt_text", "Analyze the observability files under /data/ to localize the root cause.")
    avail_files = task_json.get("data_files", {}).get("available", [])

    instruction = f"""# Real-World Multi-Modal Time-Series RCA ({case_id})

## Incident Prompt
{prompt_text}

## Available Observability Files (`/data/`)
{json.dumps(avail_files, indent=2)}
(Also inspect `/data/task_en.json` and `/data/metrics.parquet` if present.)

## Required Output Format (`/workspace/answer.json`)
Write your root-cause diagnosis as structured JSON to `/workspace/answer.json` (you may save diagnostic plots to `/workspace/plots/`):
```json
{{
  "answers": {{
    "root_cause_entity": "<root service/pod/resource name or entity_id>",
    "root_cause_entities": ["<top-1 candidate>", "<top-2 candidate>"],
    "fault_type": "<fault category or fault description, e.g. F014-httpError5xx / redisSlowCommand / cpuFullLoad>",
    "evidence_files": ["metrics.parquet", "traces.parquet"],
    "evidence_summary": "Concise factual evidence with timestamps and anomaly metrics"
  }},
  "notes": "Propagation path and reasoning"
}}
```
"""
    (task_dir / "instruction.md").write_text(instruction, encoding="utf-8")

    task_toml = f"""schema_version = "1.4"
artifacts = ["/workspace/answer.json", "/workspace/plots"]

[task]
name = "gymts/{task_id}"
description = "Real-world multi-modal observability RCA task adapted from RCA_300 ({case_id})."

[metadata]
author_name = "Jurmean"
difficulty = "hard"
category = "time-series-rca"
tags = ["gymts:v1.0", "profile:ts-qa", "source:rca300", "tier:rl-fast", "difficulty:hard"]

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 60.0
environment_mode = "separate"

[environment]
build_timeout_sec = 300.0
cpus = 2
memory_mb = 4096
storage_mb = 8192
gpus = 0
network_mode = "no-network"

[verifier.environment]
network_mode = "no-network"
cpus = 2
memory_mb = 2048
storage_mb = 2048
"""
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    env_df = f"""FROM {RUNTIME_IMAGE}

COPY data/ /data/
RUN chmod -R a-w /data && mkdir -p /workspace/plots && chown -R agent:agent /workspace
WORKDIR /workspace
"""
    (task_dir / "environment" / "Dockerfile").write_text(env_df, encoding="utf-8")

    ver_df = f"""FROM {RUNTIME_IMAGE}
COPY . /tests/
RUN chmod +x /tests/test.sh && chmod -R 700 /tests
WORKDIR /
"""
    (tests_dir / "Dockerfile").write_text(ver_df, encoding="utf-8")

    test_sh = """#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
exec python3 -I -m gymts.verifiers.ts_rca300 \\
    --answer /workspace/answer.json \\
    --gt /tests/gt_en.json \\
    --out-dir /logs/verifier
"""
    tsh = tests_dir / "test.sh"
    tsh.write_text(test_sh, encoding="utf-8")
    tsh.chmod(0o755)

    # Oracle script (only mounted in /oracle during CI oracle sanity checks; never in Agent container)
    oracle_payload = {
        "answers": {
            "root_cause_entity": primary_entity,
            "root_cause_entities": [primary_entity],
            "fault_type": primary_fault,
            "evidence_files": avail_files[:2] if avail_files else ["metrics.parquet"],
            "evidence_summary": f"Reference oracle for RCA_300 case {case_id}.",
        },
        "notes": "Oracle CI sanity verification.",
    }
    solve_sh = (
        "#!/bin/bash\nset -euo pipefail\ncat > /workspace/answer.json << 'EOF'\n"
        + json.dumps(oracle_payload, indent=2, ensure_ascii=False)
        + "\nEOF\n"
    )
    spath = sol_dir / "solve.sh"
    spath.write_text(solve_sh, encoding="utf-8")
    spath.chmod(0o755)

    provenance = {
        "schema_version": "1.0",
        "source": f"rca300/{case_id}",
        "source_archive": zip_path.name,
        "split": "heldout_test" if not rl_train_allowed else "rl_train",
        "rl_train_allowed": rl_train_allowed,
        "license": "internal-research",
    }
    (task_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return task_dir
