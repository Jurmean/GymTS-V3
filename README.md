# GymTS-V3

**Unified Time-Series Agent Runtime, Benchmark & RL Environment built natively on [Harbor](https://github.com/harbor-framework/harbor).**

GymTS does **not** fork or modify Harbor. Instead, it provides a clean, maintainable time-series domain layer on top of standard Harbor (`schema_version = "1.4"`, `verifier.environment_mode = "separate"`, `network_mode = "no-network"`, ATIF trajectories, and native `SkyRL` RL compatibility).

## Trilogy Roadmap

1. **GymTS-QA (`ts-qa`)** — *Code-Grounded Time-Series QA*: static multi-channel, noisy, long time series where agents must write Python signal processing, statistical tests, feature extraction, and diagnostic plots in the sandbox to answer structured questions (`/workspace/answer.json`).
2. **GymTS-Interact (`ts-interactive`)** — *Dynamic Environment Exploration & RCA*: multi-turn interaction with resettable local Sidecar services (metrics/logs/topology MCP & HTTP APIs, simulators) to perform root-cause localization or controlled synthesis.
3. **GymTS-Omni (`ts-code`)** — *End-to-End Algorithm Development & Delivery*: unified runtime adding PyTorch/ML forecasting, anomaly detection, and classification with rolling-origin backtests, causal canary leakage detection, dual-baseline smooth RL rewards, and externalized tree-search agents.

## Architecture

- **Unified Runtime Image (`docker/runtime.Dockerfile` -> `gymts-runtime:v1`)**: Python 3.12 + NumPy/Pandas/PyArrow/SciPy/Statsmodels/Scikit-learn/LightGBM + Matplotlib/Seaborn/Pillow (plotting) + PyTorch (DL/GPU) + `gymts` verifiers.
- **Two Sandbox Data Forms + Live Outside Core**:
  - Inside Harbor sandboxes: only **(1) static read-only Parquet snapshots** and **(2) resettable local Sidecars**.
  - Real Live Testbeds stay outside the RL kernel: left side records fresh zero-contamination snapshots; right side runs shadow evaluation on final delivered models.
- **Full Specification**: see [docs/PROTOCOL.md](docs/PROTOCOL.md) and [docs/HARBOR_RESEARCH.md](docs/HARBOR_RESEARCH.md).

## Quickstart

```bash
# 1. Build unified sandbox runtime image
docker build -f docker/runtime.Dockerfile -t gymts-runtime:v1 .

# 2. Generate the 3 zero-contamination GymTS-QA demo tasks
python3 -m gymts.cli generate-qa --output-dir tasks
python3 -m gymts.cli check-task tasks

# 3. Validate & run with Harbor (Oracle & NOP sanity check)
./scripts/run_harbor.sh lint tasks/qa_synth_signal_structure
./scripts/run_harbor.sh run -p tasks/qa_synth_signal_structure -a oracle
./scripts/run_harbor.sh run -p tasks/qa_synth_signal_structure -a nop
```
