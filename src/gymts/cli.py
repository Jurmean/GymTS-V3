"""GymTS CLI: generate QA/Code suites & RL pools, adapt real datasets (RCA_300, atlas), and validate tasks."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

from gymts.adapters.atlas import ATLAS_ADAPTERS, adapt_atlas_suite
from gymts.adapters.rca300 import adapt_rca300_case
from gymts.generators.code_synth import build_multivar_forecast_code_task
from gymts.generators.qa_registry import QA_FAMILIES, generate_qa_suite


FORBIDDEN_ENV_PATTERNS = ("private_data", "private_test", "qa_spec.json", "ground_truth.json", "gt_en.json", "gt.json")


def cmd_generate_qa(args: argparse.Namespace) -> int:
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    fams = [f.strip() for f in args.families.split(",") if f.strip()] if args.families else None
    created = generate_qa_suite(out_root, split=args.split, per_family=args.per_family, families=fams)
    for path in created:
        print(f"[OK] Generated QA task: {path}")
    print(f"Total generated ({args.split}): {len(created)}")
    return 0


def cmd_generate_code(args: argparse.Namespace) -> int:
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    if args.split == "eval":
        created.append(build_multivar_forecast_code_task(out_root))
    else:
        for k in range(args.count):
            created.append(
                build_multivar_forecast_code_task(
                    out_root,
                    seed=200000 + k,
                    split="rl_train",
                    rl_train_allowed=True,
                    task_id=f"fcst_rl_multivar_{k:03d}",
                )
            )
    for path in created:
        print(f"[OK] Generated Code task: {path}")
    return 0


def cmd_adapt_rca300(args: argparse.Namespace) -> int:
    src_dir = Path(args.source_dir).resolve()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if args.cases:
        zips = [src_dir / f"{c.strip()}.zip" for c in args.cases.split(",") if c.strip()]
    else:
        zips = sorted(src_dir.glob("*.zip"))[: args.limit]

    for zp in zips:
        if not zp.is_file():
            print(f"[FAIL] Missing archive: {zp}", file=sys.stderr)
            return 1
        td = adapt_rca300_case(zp, out_root, rl_train_allowed=args.rl_train)
        print(f"[OK] Adapted RCA_300 task: {td}")
    return 0


def cmd_adapt_atlas(args: argparse.Namespace) -> int:
    atlas_root = Path(args.atlas_root).resolve()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    selected = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else None
    created = adapt_atlas_suite(atlas_root, out_root, datasets=selected)
    for td in created:
        print(f"[OK] Adapted atlas task: {td}")
    print(f"Total adapted atlas tasks: {len(created)}")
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

    prov = json.loads((task_dir / "provenance.json").read_text(encoding="utf-8"))
    for key in ("source", "split", "license", "rl_train_allowed"):
        if key not in prov:
            errors.append(f"provenance.json missing required key: {key}")

    env_dir = task_dir / "environment"
    for p in env_dir.rglob("*"):
        rel_str = str(p.relative_to(env_dir))
        for bad in FORBIDDEN_ENV_PATTERNS:
            if bad in rel_str:
                errors.append(f"Forbidden private/truth file inside environment/: {rel_str}")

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

    p_gen = sub.add_parser("generate-qa", help="Generate GymTS-QA eval suite or scalable disjoint RL training pool")
    p_gen.add_argument("--output-dir", default="tasks", help="Target tasks directory")
    p_gen.add_argument("--split", choices=["eval", "rl-train"], default="eval")
    p_gen.add_argument("--per-family", type=int, default=1, help="Number of tasks per family (for rl-train)")
    p_gen.add_argument("--families", default="", help=f"Comma-separated subset of {','.join(QA_FAMILIES)}")
    p_gen.set_defaults(func=cmd_generate_qa)

    p_code = sub.add_parser("generate-code", help="Generate GymTS ts-code forecasting eval or RL tasks")
    p_code.add_argument("--output-dir", default="tasks", help="Target tasks directory")
    p_code.add_argument("--split", choices=["eval", "rl-train"], default="eval")
    p_code.add_argument("--count", type=int, default=1, help="Number of RL tasks to generate")
    p_code.set_defaults(func=cmd_generate_code)

    p_rca = sub.add_parser("adapt-rca300", help="Convert local RCA_300 zip archives into Harbor 1.4 tasks")
    p_rca.add_argument("--source-dir", required=True, help="Directory containing tXXX.zip archives")
    p_rca.add_argument("--cases", default="", help="Comma-separated case IDs (e.g. t309,t304)")
    p_rca.add_argument("--limit", type=int, default=5, help="Max archives to convert if --cases omitted")
    p_rca.add_argument("--output-dir", default="tasks_local/rca300", help="Output directory (gitignored for large zips)")
    p_rca.add_argument("--rl-train", action="store_true", help="Mark provenance rl_train_allowed=true")
    p_rca.set_defaults(func=cmd_adapt_rca300)

    p_atlas = sub.add_parser("adapt-atlas", help="Convert local atlas CAS datasets into Harbor 1.4 tasks")
    p_atlas.add_argument(
        "--atlas-root",
        required=True,
        help="Root directory containing datasets/atlas and objects/sha256",
    )
    p_atlas.add_argument(
        "--datasets",
        default="",
        help=f"Comma-separated subset of {','.join(ATLAS_ADAPTERS)} (default: all)",
    )
    p_atlas.add_argument("--output-dir", default="tasks_local/atlas", help="Output directory (gitignored for large datasets)")
    p_atlas.set_defaults(func=cmd_adapt_atlas)

    p_chk = sub.add_parser("check-task", help="Validate one task directory or all tasks in a directory")
    p_chk.add_argument("path", help="Path to a task directory or tasks/ root")
    p_chk.set_defaults(func=cmd_check_task)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
