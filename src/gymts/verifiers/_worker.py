"""Unprivileged inference worker invoked by ts_code verifier.

Runs under a dropped UID/GID (no read access to /tests or /logs/verifier) to
prevent adversarial agent code from reading hidden test truth or forging rewards.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd


def _load_solution_class(solution_dir: Path):
    model_path = solution_dir / "model.py"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing {model_path}")
    sys.path.insert(0, str(solution_dir))
    spec = importlib.util.spec_from_file_location("gymts_agent_model", model_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, "TimeSeriesSolution", None)
    if cls is None:
        raise AttributeError("model.py must define class TimeSeriesSolution")
    return cls


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution-dir", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--future", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    args = parser.parse_args(argv)

    tracemalloc.start()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    history_df = pd.read_parquet(args.history)
    future_df = pd.read_parquet(args.future) if args.future.is_file() else None

    cls = _load_solution_class(args.solution_dir)
    sol = cls()

    t0 = time.perf_counter()
    sol.load(args.solution_dir / "artifacts")
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred_df = sol.predict(history_df, future_df, metadata)
    predict_sec = time.perf_counter() - t1

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pred_df.to_parquet(args.output, index=False)
    args.stats.write_text(
        json.dumps(
            {
                "load_sec": load_sec,
                "predict_sec": predict_sec,
                "peak_memory_mb": peak_bytes / (1024 * 1024),
            }
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
