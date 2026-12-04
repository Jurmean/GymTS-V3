"""Unified registry & parametric RL pool generator across all 6 GymTS-QA task families."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from gymts.generators.qa_hard import (
    build_confounded_panel_task,
    build_irregular_sync_task,
    build_spectral_fault_task,
)
from gymts.generators.qa_synth import (
    build_anomaly_attribution_task,
    build_leakage_audit_task,
    build_signal_structure_task,
)


def _wrap_medium(fn: Callable[..., Path], default_id: str) -> Callable[..., Path]:
    def _builder(
        out_root: Path,
        seed: int,
        split: str = "heldout_test",
        rl_train_allowed: bool = False,
        task_id: str = default_id,
    ) -> Path:
        # Medium builders write into default_id; if custom task_id requested for RL pools, rename directory & metadata cleanly
        if task_id == default_id:
            td = fn(out_root, seed=seed)
        else:
            import json
            import shutil

            tmp_root = out_root / f".tmp_{task_id}"
            tmp_root.mkdir(parents=True, exist_ok=True)
            built = fn(tmp_root, seed=seed)
            td = out_root / task_id
            if td.exists():
                shutil.rmtree(td)
            shutil.move(str(built), str(td))
            shutil.rmtree(tmp_root, ignore_errors=True)
            # Update task_id inside task.toml, qa_spec.json, and provenance.json
            toml_p = td / "task.toml"
            toml_p.write_text(
                toml_p.read_text(encoding="utf-8").replace(f"gymts/{default_id}", f"gymts/{task_id}"),
                encoding="utf-8",
            )
            spec_p = td / "tests" / "qa_spec.json"
            spec = json.loads(spec_p.read_text(encoding="utf-8"))
            spec["task_id"] = task_id
            spec_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            prov_p = td / "provenance.json"
            prov = json.loads(prov_p.read_text(encoding="utf-8"))
            prov["split"] = split
            prov["rl_train_allowed"] = rl_train_allowed
            prov_p.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return td

    return _builder


QA_FAMILIES: dict[str, tuple[str, int, Callable[..., Path]]] = {
    # family_key: (canonical_eval_id, eval_seed, builder_fn)
    "signal_structure": ("qa_synth_signal_structure", 20261201, _wrap_medium(build_signal_structure_task, "qa_synth_signal_structure")),
    "leakage_audit": ("qa_synth_leakage_audit", 20261202, _wrap_medium(build_leakage_audit_task, "qa_synth_leakage_audit")),
    "anomaly_attribution": ("qa_synth_anomaly_attribution", 20261203, _wrap_medium(build_anomaly_attribution_task, "qa_synth_anomaly_attribution")),
    "irregular_sync": ("qa_synth_irregular_sync", 20261204, build_irregular_sync_task),
    "spectral_fault": ("qa_synth_spectral_fault", 20261205, build_spectral_fault_task),
    "confounded_panel": ("qa_synth_confounded_panel", 20261206, build_confounded_panel_task),
}


def generate_qa_suite(
    out_root: Path,
    split: str = "eval",
    per_family: int = 1,
    families: list[str] | None = None,
) -> list[Path]:
    """Generate either canonical held-out eval tasks or a disjoint RL training pool.

    - split == "eval": uses fixed held-out seeds 20261201..20261206 (1 task per family).
    - split == "rl-train": uses strictly disjoint seed range 100000+ (N tasks per family).
    """
    selected = families or list(QA_FAMILIES.keys())
    created: list[Path] = []
    for f_idx, fam in enumerate(selected):
        if fam not in QA_FAMILIES:
            raise ValueError(f"Unknown QA family: {fam!r}. Choices: {sorted(QA_FAMILIES)}")
        eval_id, eval_seed, builder = QA_FAMILIES[fam]
        if split == "eval":
            created.append(
                builder(
                    out_root,
                    seed=eval_seed,
                    split="heldout_test",
                    rl_train_allowed=False,
                    task_id=eval_id,
                )
            )
        elif split == "rl-train":
            for k in range(per_family):
                rl_seed = 100000 + f_idx * 10000 + k
                rl_id = f"qa_rl_{fam}_{k:03d}"
                created.append(
                    builder(
                        out_root,
                        seed=rl_seed,
                        split="rl_train",
                        rl_train_allowed=True,
                        task_id=rl_id,
                    )
                )
        else:
            raise ValueError(f"Unsupported split: {split!r} (expected 'eval' or 'rl-train')")
    return created
