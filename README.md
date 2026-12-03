# GymTS-V3

**Unified Time-Series Agent Runtime, Benchmark & RL Environment built natively on [Harbor](https://github.com/harbor-framework/harbor).**

GymTS does **not** fork or modify Harbor. It provides a clean, portable time-series domain layer on top of standard Harbor (`schema_version = "1.4"`, `verifier.environment_mode = "separate"`, `network_mode = "no-network"`, ATIF trajectories, and native `SkyRL` RL integration).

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

# Optional: custom PyPI mirror or CUDA wheel matching your host NVIDIA driver (e.g. CUDA 12.4)
# docker build -f docker/runtime.Dockerfile -t gymts-runtime:v1 \
#   --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 .

# 2. Generate & validate the zero-contamination GymTS-QA seed tasks
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/repo" -w /repo gymts-runtime:v1 \
  gymts generate-qa --output-dir /repo/tasks
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/repo" -w /repo gymts-runtime:v1 \
  gymts check-task /repo/tasks

# 3. Validate & run with standard Harbor
harbor lint tasks/qa_synth_signal_structure
harbor run --path tasks --agent oracle --n-concurrent 3
harbor run --path tasks --agent nop --n-concurrent 3
```
