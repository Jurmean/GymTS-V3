"""GymTS CLI: generate synthetic QA tasks, scaffold new tasks, and validate task compliance."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

from gymts.generators.qa_synth import generate_qa_demo_suite


FORBIDDEN_ENV_PATTERNS = ("private_data", "private_test", "qa_spec.json", "ground_truth.json")


def cmd_generate_qa(args: argparse.Namespace) -> int:
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    created = generate_qa_demo_suite(out_root)
    for path in created:
        print(f"[OK] Generated task: {path}")
    return 0


def check_single_task(task_dir: Path) -> list[str]:
    errors: list[str] = []
    required_files = [
        "task.toml",
        "instruction.md",
        "provenance.json",
        "environment/Dockerfile",
        "tests/test.sh",
        "solution/solve.sh",
    ]
    for rel in required_files:
        if not (task_dir / rel).is_file():
            errors.append(f"Missing required file: {rel}")

    if errors:
        return errors

    # 1. Validate task.toml against GymTS Harbor-1.4 policy
    cfg = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    if cfg.get("schema_version") not in {"1.3", "1.4"}:
        errors.append(f"task.toml schema_version should be 1.3 or 1.4, got {cfg.get('schema_version')!r}")

    env_cfg = cfg.get("environment", {})
    if env_cfg.get("network_mode") != "no-network":
        errors.append("environment.network_mode must be 'no-network' to prevent cheating")

    ver_cfg = cfg.get("verifier", {})
    if ver_cfg.get("environment_mode") != "separate":
        errors.append("verifier.environment_mode should be 'separate' for clean verifier isolation")

    if not cfg.get("artifacts"):
        errors.append("task.toml must declare top-level artifacts = [...] for separate verifier transfer")

    # 2. Validate provenance.json
    prov = json.loads((task_dir / "provenance.json").read_text(encoding="utf-8"))
    for key in ("source", "split", "license", "rl_train_allowed"):
        if key not in prov:
            errors.append(f"provenance.json missing required key: {key}")

    # 3. Ensure zero private/truth files leaked into environment/
    env_dir = task_dir / "environment"
    for p in env_dir.rglob("*"):
        rel_str = str(p.relative_to(env_dir))
        for bad in FORBIDDEN_ENV_PATTERNS:
            if bad in rel_str:
                errors.append(f"Forbidden private/truth file inside environment/: {rel_str}")

    # 4. Validate eval spec if ts-code
    eval_toml = task_dir / "tests" / "gymts_eval.toml"
    if eval_toml.is_file():
        ecfg = tomllib.loads(eval_toml.read_text(encoding="utf-8"))
        b = ecfg.get("baselines", {})
        naive = float(b["naive_score"])
        strong = float(b["strong_score"])
        lower = bool(ecfg.get("lower_is_better", True))
        if (lower and not (strong < naive)) or ((not lower) and not (strong > naive)):
            errors.append(f"Invalid baselines in gymts_eval.toml: strong={strong} must beat naive={naive}")

    return errors


def cmd_check_task(args: argparse.Namespace) -> int:
    target = Path(args.path).resolve()
    task_dirs = [target] if (target / "task.toml").is_file() else sorted(p.parent for p in target.glob("*/task.toml"))
    if not task_dirs:
        print(f"[FAIL] No Harbor tasks found under {target}", file=sys.stderr)
        return 1

    any_failed = False
    for td in task_dirs:
        errs = check_single_task(td)
        if errs:
            any_failed = True
            print(f"[FAIL] {td.name}:")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[PASS] {td.name}")
    return 1 if any_failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gymts", description="GymTS CLI for Harbor-based Time-Series Tasks")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-qa", help="Generate zero-contamination GymTS-QA synthetic task suite")
    p_gen.add_argument("--output-dir", default="tasks", help="Target tasks directory")
    p_gen.set_defaults(func=cmd_generate_qa)

    p_chk = sub.add_parser("check-task", help="Validate one task directory or all tasks in a directory")
    p_chk.add_argument("path", help="Path to a task directory or tasks/ root")
    p_chk.set_defaults(func=cmd_check_task)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
