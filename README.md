# GymTS-V3

**Unified Time-Series Agent Runtime, Benchmark & RL Environment built natively on [Harbor](https://github.com/harbor-framework/harbor).**

GymTS does **not** fork or modify Harbor. It provides a clean, portable time-series domain layer on top of standard Harbor (`schema_version = "1.4"`, `verifier.environment_mode = "separate"`, `network_mode = "no-network"`, ATIF trajectories, and native `SkyRL` RL integration).

## Trilogy Roadmap

1. **GymTS-QA (`ts-qa`)** — *Code-Grounded Time-Series QA*: static multi-channel, noisy, long, and confounded time series where agents write Python signal processing, statistical tests, panel regressions, and diagnostic plots in the sandbox to output `/workspace/answer.json`.
2. **GymTS-Interact (`ts-interactive`)** — *Dynamic Environment Exploration & RCA*: multi-turn exploration with resettable local Sidecar services (metrics/logs/topology MCP & HTTP APIs) or real multi-modal observability benchmarks (`RCA_300` adapter).
3. **GymTS-Omni (`ts-code`)** — *End-to-End Algorithm Development & Delivery*: unified runtime for ML/PyTorch forecasting, streaming anomaly detection, and classification with rolling-origin backtests, Causal Canary leakage detection, privilege-isolated worker execution, and dual-baseline smooth RL rewards.

## Included Task Suite, Scalable RL Pools & Real Dataset Adapters

### Canonical Held-Out Evaluation Tasks (`tasks/`)
| Task ID | Profile | Difficulty | Core Capability Tested |
|---|---|---|---|
| `qa_synth_signal_structure` | `ts-qa` | medium | Missing-data FFT secondary period, deseasonalized CUSUM changepoint, lead-lag driver, flatline scan |
| `qa_synth_leakage_audit` | `ts-qa` | medium | Asymmetric lead-lag look-ahead leakage audit, multi-feature blackout window, volatility regime shift |
| `qa_synth_anomaly_attribution` | `ts-qa` | medium | 12-service cascading anomaly onset, benign CPU decoy rejection, affected set F1, interval IoU |
| `qa_synth_irregular_sync` | `ts-qa` | hard | Dual-table irregular timestamps, hidden clock offset, corrupted duplicates, robust Huber gain under outliers |
| `qa_synth_spectral_fault` | `ts-qa` | hard | 100 Hz telemetry with matched time-domain stats hiding transient AM sideband fault (STFT + Hilbert envelope) |
| `qa_synth_confounded_panel` | `ts-qa` | hard | 4-table retail panel with Simpson's Paradox confounder (requires controlled panel DiD regression) |
| `fcst_synth_multivar_24h` | `ts-code` | medium | 4-window rolling-origin 24h forecasting with known future covariates, Causal Canary guard, dual-baseline reward |

### Real-World Multi-Domain Adapters (`tasks_local/`, gitignored)
- **Unified `atlas` Multi-Domain CAS Adapter** (`energy`, `industrial-security`, `cloud-cluster`, `industrial-vibration` — materializes 4 `ts-qa` + 2 `ts-code` tasks including forecasting `MASE` and strictly-causal streaming anomaly detection `PR-AUC`):
  ```bash
  gymts adapt-atlas --atlas-root /path/to/atlas_data --output-dir tasks_local/atlas
  ```
  | Task ID | Profile | Domain | Real Dataset |
  |---|---|---|---|
  | `qa_atlas_aemo_nem_grid` | `ts-qa` | Energy Grid | AEMO NEM 5-region 30-min demand (July 2026) |
  | `fcst_atlas_aemo_nem_48step` | `ts-code` | Energy Grid | AEMO NEM 4-window 48-step rolling forecasting (`MASE`) |
  | `qa_atlas_batadal_cyber` | `ts-qa` | Water SCADA Security | BATADAL 43-sensor cyber-attack telemetry audit |
  | `ad_atlas_batadal_cyber` | `ts-code` | Water SCADA Security | BATADAL strictly-causal streaming anomaly detection (`PR-AUC` + Causal Canary) |
  | `qa_atlas_alibaba_gpu` | `ts-qa` | Cloud GPU Cluster | Alibaba GPU2025-DLRM disaggregated scheduling trace |
  | `qa_atlas_cwru_bearing` | `ts-qa` | Industrial Vibration | CWRU motor bearing Drive-End / Fan-End `.mat` recordings |

- **Real-World `RCA_300` Multi-Modal Adapter** (`281+` real microservice observability cases with `alerts/events/logs/metrics/profiling/traces/topology` + deterministic `gt_en.json` scoring):
  ```bash
  gymts adapt-rca300 --source-dir /path/to/RCA_300 --cases t309,t304 --output-dir tasks_local/rca300
  ```

- **Scalable Disjoint RL Training Pools**: generate arbitrarily many disjoint-seed tasks (`seed >= 100000`) for SkyRL / verl GRPO training:
  ```bash
  gymts generate-qa --split rl-train --per-family 20 --output-dir tasks_local/rl_train_qa
  gymts generate-code --split rl-train --count 20 --output-dir tasks_local/rl_train_code
  ```

## Quickstart

```bash
# 1. Build unified sandbox runtime image
docker build -f docker/runtime.Dockerfile -t gymts-runtime:v1 .

# Optional: custom PyPI mirror or CUDA wheel matching host NVIDIA driver (e.g. CUDA 12.4)
# docker build -f docker/runtime.Dockerfile -t gymts-runtime:v1 \
#   --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 .

# 2. Validate task compliance
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/repo" -w /repo gymts-runtime:v1 \
  gymts check-task /repo/tasks

# 3. Run with standard Harbor
harbor lint tasks/qa_synth_spectral_fault
harbor run --path tasks --agent oracle --n-concurrent 4
harbor run --path tasks --agent terminus-2 --model <provider/model> --n-concurrent 4
```

See [docs/PROTOCOL.md](docs/PROTOCOL.md) and [docs/HARBOR_RESEARCH.md](docs/HARBOR_RESEARCH.md) for the complete specification.
