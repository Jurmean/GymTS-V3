# Harbor 框架深度技术调研与 GymTS 落地指南

> **调研对象**：[Harbor Framework](https://github.com/harbor-framework/harbor)（Laude Institute / Terminal-Bench 团队出品，官网：[harborframework.com](https://harborframework.com/)）  
> **调研目的**：摸清 Harbor 的真实架构、原生扩展点、RL 生态对接方式与真实短板，明确 **GymTS 应该直接复用什么、自己只写哪几块薄层、以及下一步如何动手落地**。

---

## 一、核心结论（先看判断）

1. **完全不需要 fork / 魔改 Harbor 源码**。Harbor 已经把多容器沙箱（`docker-compose.yaml`）、MCP 工具服务（`mcp_servers`）、独立裁判容器（`environment_mode = "separate"`）、GPU 申请（`gpus`）、外部 Agent 插件（`--agent-import-path`）、私有任务仓库（`--repo` / `registry.json`）、标准轨迹格式（ATIF）和 Web 看板（`harbor view`）全部原生做好了。
2. **不需要再引入 OpenEnv**。`SkyRL` 已原生内置 `skyrl.integration.harbor`（`HarborTaskDataset` + `HarborGenerator`），可直接驱动 Harbor 跑多轮 GRPO/PPO，省掉整整一层代理与维护成本。
3. **你笔记里的“Code 任务（离线/在线）+ Agent 任务（RCA/数据合成/探索）+ 树搜索按轮迭代”可以 100% 统一在单一 Harbor 底座上**：
   - Code 与 Agent 任务 $\rightarrow$ 同一套 Harbor 任务格式，仅区分 **交付物契约、Sidecar 工具与裁判模板**；
   - 树搜索（类似 AIDE/MCTS）$\rightarrow$ 通过 Harbor 的 `--agent-import-path` 外挂为独立 `BaseAgent` 插件，绝不侵入环境内核。

---

## 二、Harbor 架构与代码结构全景

### 2.1 核心运行模型

Harbor 的运行时只有 4 个核心对象，层级非常干净：

```text
Job (一次批量评测 / 实验，对应一次 harbor run)
 └── Trial (单次尝试 = 1 个 Agent 在 1 个 Task 上的 1 次 Rollout)
      ├── BaseEnvironment   沙箱生命周期（exec / 文件传输 / 健康检查 / 销毁）
      ├── BaseAgent         Agent 策略与循环（setup + run，输出 ATIF 轨迹）
      └── Verifier          独立评测（执行 tests/test.sh，产出 reward.txt / reward.json）
```

### 2.2 源码关键模块（`src/harbor/`）

| 目录/模块 | 职责 | GymTS 如何使用 |
|---|---|---|
| `src/harbor/environments/` | `BaseEnvironment` 抽象 + 10+ 沙箱后端：`docker`（本地默认）、`daytona`、`modal`、`e2b`、`runloop`、`gke`、`apple_container` 等 | **100% 复用**，本地用 Docker，大规模 RL 切云端/K8s |
| `src/harbor/agents/` | `BaseAgent` / `BaseInstalledAgent` + 内置主流 Agent（Claude Code、OpenHands、OpenCode、Aider、Codex CLI、Oracle） | 评测时直接用内置 Agent；树搜索写自己的 `BaseAgent` 子类，经 `--agent-import-path` 挂载 |
| `src/harbor/cli/` | Typer CLI（`run`、`tasks`、`datasets`、`check`、`view`、`serve`、`adapters`） | **直接复用** CLI 执行、校验与可视化 |
| `adapters/` | 外部基准转换器（Terminal-Bench、SWE-bench、MLE-bench、GAIA、CyberGym 等） | **重点参考模式**：把现有时序基准（TimeSeriesGym、GIFT-Eval、TSB-AD 等）写成 Adapter 批量产任务 |
| `rfcs/0001-trajectory-format.md` | **ATIF（Agent Trajectory Interchange Format）**轨迹标准 | **直接采用**作为 GymTS 轨迹规范 |

---

## 三、Harbor 最关键的 6 个原生能力（刚好精准命中 GymTS 需求）

### 3.1 标准任务目录与配置（`task.toml`）

```text
tasks/<task-name>/
├── task.toml              # 元数据、超时、CPU/内存/GPU、网络、MCP、Verifier 模式
├── instruction.md         # 给 Agent 的自然语言任务指令
├── environment/
│   ├── Dockerfile         # Agent 主容器（main）定义
│   └── docker-compose.yaml# [可选] 多容器编排（Sidecar 服务：验证服务/仿真器/数据库/MCP）
├── tests/
│   ├── Dockerfile         # [可选] 当 verifier.environment_mode = "separate" 时的独立裁判镜像
│   └── test.sh            # 评测脚本，向 /logs/verifier/reward.txt 或 reward.json 写分
└── solution/
    └── solve.sh           # Oracle 参考解（harbor run -a oracle 验证任务本身无 bug）
```

**原生 GPU 与隔离配置示例（`task.toml`）：**
```toml
version = "1.0"

[metadata]
author_name = "gymts"
difficulty = "medium"
category = "time-series"
tags = ["gymts:v0.2", "profile:code-offline", "tier:rl-fast"]

[agent]
timeout_sec = 300.0

[verifier]
timeout_sec = 60.0
environment_mode = "separate"          # 关键！支持 "shared"（默认同容器）或 "separate"（独立干净容器）

[environment]
build_timeout_sec = 300.0
cpus = 4
memory = "8G"
storage = "10G"
gpus = 0                               # GPU 任务设为 1，并配 gpu_types = ["a100"]
allow_internet = false                 # 默认断网防作弊
```

> **特别亮点：`verifier.environment_mode = "separate"`**  
> Harbor 原生支持将 Verifier 运行在**完全独立的裁判容器**（`tests/Dockerfile`）中，仅从 Agent 容器拷贝声明好的产物文件进入裁判容器进行打分。这对防止时序 Agent 篡改系统库、留后台进程改分数、或偷读测试集是极强的原生安全隔离！

### 3.2 多容器 Sidecar + 原生 MCP 工具注入（解决非 Coding 交互任务 & 双分数隔离！）

Harbor 保留 `main` 作为 Agent 主容器名，其余 compose 服务自动作为同内网 **Sidecar** 运行，并可在 `task.toml` 中声明 MCP Server（兼容 Claude Code / Codex / 自定义 Agent 自动发现工具）：

```yaml
# environment/docker-compose.yaml
services:
  main:
    depends_on:
      ts-env-service:
        condition: service_healthy
  ts-env-service:                      # 可以是: ① 公开验证集评测服务; ② RCA 指标/日志/链路 MCP; ③ 在线仿真回放网关
    build:
      context: ./service
    expose:
      - "8000"
    healthcheck:
      test: ["CMD", "python", "-c", "import socket; s=socket.create_connection(('localhost',8000),2); s.close()"]
      interval: 2s
      retries: 15
```

```toml
# task.toml 中声明，Agent 自动发现交互工具
[[environment.mcp_servers]]
name = "ts-env-service"
transport = "streamable-http"
url = "http://ts-env-service:8000/mcp"
```

**这一原生能力直接解决你的两大核心诉求：**
- **Code 任务的“中间交付拿 Dev Reward”**：把公开验证集（或开发模拟器）放进 `eval-sidecar`，`main` 容器调 HTTP/CLI/MCP 提交模型拿 Dev 分，物理上读不到验证集真值，也碰不到 `tests/` 的隐藏测试集！
- **Agent 任务（RCA / 数据合成 / 探索）**：把 Prometheus/日志/拓扑数据库、合成数据分布检查器、或交互式探索接口封装为 Sidecar（CLI 或 MCP），Agent 在同一套 Harbor 容器里即可多轮交互、写分析脚本并产出最终结论。

### 3.3 外部自定义 Agent 插件（解决树搜索外置）

无需改动 Harbor 任何一行代码，写一个继承 `BaseAgent` 的类并通过 `--agent-import-path` 加载：

```python
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.agents.context import AgentContext

class TreeSearchTSAgent(BaseAgent):
    async def setup(self, environment: BaseEnvironment) -> None:
        await super().setup(environment)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        # 1. 多轮在容器内编辑代码并调用 eval-sidecar 获取 Dev Reward
        # 2. 保存 (代码快照, 轨迹节点, Dev Reward) 到内存搜索树
        # 3. 按 UCB/贪心策略回退或分支继续优化，最终将最优方案留在 /workspace/solution/
        pass
```

调用命令：
```bash
harbor run -p ./tasks -a gymts.agents.tree_search:TreeSearchTSAgent -m openai/gpt-4o --n-concurrent 4
```

### 3.4 私有 Registry 与分发机制（支撑“时序界的 Harbor”任务集市）

Harbor 支持直接从本地目录、Git 仓库或 `registry.json` / `dataset.toml` 拉取任务集：
```bash
# 本地目录运行
harbor run -p ./tasks -a oracle

# 单任务快速调试
harbor run -t ./tasks/fcst_energy_load_24h -a oracle

# 远程 Git 仓库（组内/开源社区共享任务集市）
harbor run --repo <org/gymts-tasks> -p ./tasks -a claude-code -m <model>

# 本地 Web 可视化查看所有 Trial 分数与轨迹
harbor view ./jobs
```

### 3.5 ATIF 标准化轨迹（`trajectory.json`）

Harbor 每次运行自动产出目录：
```text
jobs/<job_id>/tasks/<task_name>/trials/<trial_id>/
├── result.json              # 最终分数、耗时、Token、成本、异常状态
├── trial.log                # 容器与框架运行日志
├── agent/trajectory.json    # ATIF-v1.8 标准轨迹（steps/tool_calls/observations/metrics/subagent_trajectories）
└── verifier/reward.txt      # Verifier 写出的最终 Reward（及 reward.json）
```
ATIF 已有官方 PyPI 包 `atif`、Harbor Viewer 以及 NVIDIA NeMo / Letta 等生态解析器，天然可用于调试可视化、SFT 清洗和 RL 训练。

### 3.6 直接对接 Agentic RL（无需 OpenEnv）

- **SkyRL（推荐首选）**：原生内置 `skyrl.integration.harbor`（`HarborTaskDataset` + `HarborGenerator`），直接把本地 `./tasks` 目录加载进 GRPO/PPO 训练循环，用 vLLM 采样 + Harbor 并发容器执行 + Verifier 结算 Reward，**不需要 OpenEnv 代理层**。
- **verl / TRL**：社区也均以 Harbor 任务格式为标准输入。只要你的任务遵守 Harbor 规范，未来换任何 RL 框架都不需要重写任务。

---

## 四、Harbor 的真实局限与踩坑点（GymTS 必须自己补的课）

调研完不能只看优点，以下 **6 个真实短板** 是 Harbor 官方没做（或做不到位）、必须由 `GymTS` 自己通过工程规范兜底的地方：

| # | Harbor 的局限/坑点 | 对 GymTS 的具体影响 | GymTS 的工程解法 |
|---|---|---|---|
| 1 | **无时序领域的数据契约与防泄漏能力** | 通用 `pytest` 拦不住 Look-ahead Bias（全局归一化、随机切分、非因果特征）和指标量级不可比 | 实现 **`gymts.verifiers`**：统一滚动原点回测 + 因果金丝雀扰动测试（Canary Test）+ 双基线归一化 Reward |
| 2 | **`shared` 评测模式存在 Reward Hacking 风险** | 社区已有案例：Agent 改环境依赖、留后台进程伪造输出、或读残留参考解 | 优先使用 Harbor 原生 **`environment_mode = "separate"`**；或 `shared` 模式下强制非 root 运行 Agent + 降权子进程评测 |
| 3 | **长轨迹 ATIF 体积膨胀** | 时序训练若打印上千行 PyTorch/LightGBM 进度条，会把 `trajectory.json` 撑到几十 MB，卡死 Viewer 与 RL 数据加载 | 基础镜像内置封装工具（`gymts-run` / `local_check.py`），自动静默进度条、裁剪冗余 stdout，完整日志落盘文件按需查看 |
| 4 | **无原生“单机多卡 GPU 自动排程”** | 本地 `docker` 后端设 `gpus = 1` 并发跑时，缺乏细粒度卡位隔离与显存超卖保护 | 严格执行 `tier:rl-fast`（纯 CPU 进在线 RL）；GPU 并发任务优先走云端后端（Modal/K8s）或加轻量 GPU 锁队列 |
| 5 | **同步容器生命周期不适合“真·实时慢反馈 Live Testbed”** | 若在线测试床要等真实世界数小时才出结果，容器干等会拖垮并发池 | 落地 **双模式 Testbed Gateway**：RL/开发期走 **Replay Mode（加速确定性回放）**；实盘/真 Live 走异步 Shadow 结算 |
| 6 | **环境漂移（Image Drift）与 CLI 环境变量坑** | Dockerfile 写 `pip install lightgbm` 不锁版本会导致任务过两月跑挂；部分版本 `harbor exec` 会遮蔽环境变量 | 提供**锁死版本的官方 `gymts-base` 基础镜像**，禁止子任务联网装包；统一用 `harbor run` 执行与 CI 回归 |

---

## 五、清晰的职责边界：GymTS 到底要写什么？（极简高可维护架构）

把所有不该自己写的全部甩给 Harbor 和 SkyRL 后，`GymTS` 本身的代码库应该非常干净、轻薄，只需要 **5 个核心目录**：

```text
GymTS/
├── docker/
│   ├── base-cpu.Dockerfile         # 锁版本的时序统一基础镜像（pandas/polars/lgb/statsforecast/torch-cpu + gymts）
│   └── base-gpu.Dockerfile         # [二期] GPU 基础镜像
├── src/gymts/                      # 极薄核心 Python 包（可 pip install -e .）
│   ├── schemas.py                  # 统一长表数据 Schema & 任务元数据校验（Pydantic）
│   ├── contracts.py                # Code 任务 TimeSeriesSolution 基类 / Agent 任务交付 Schema
│   ├── verifiers/                  # 【核心壁垒】三套可复用确定性裁判
│   │   ├── code_offline.py         # 滚动回测 + 因果金丝雀测试 + 双基线归一化 Reward
│   │   ├── code_online.py          # 闭环仿真/回放流评测器
│   │   └── interactive.py          # RCA（根因F1/恢复检查）& 数据合成（保真度+TSTR）裁判
│   ├── sidecars/                   # 【核心壁垒】可复用 Sidecar 模板（供 docker-compose.yaml 直接引用）
│   │   ├── eval_server.py          # 隔离 Dev 验证服务（支持树搜索/多轮拿 Dev Reward，不泄私密集）
│   │   ├── replay_gateway.py       # 双模式网关（Replay 回放模式 / Live 桥接模式同协议切换）
│   │   └── rca_mcp_server.py       # 时序 RCA 通用 MCP 工具模板（查指标/日志/拓扑）
│   ├── agents/                     # [二期] 外置策略层（不侵入环境！）
│   │   └── tree_search.py          # 继承 Harbor BaseAgent 的树形迭代搜索 Agent
│   └── cli.py                      # gymts new-task（脚手架）+ gymts validate-task（6项入库CI门禁+红队防作弊自测）
├── adapters/                       # [二期] 将外部时序基准批量转为 Harbor 任务包的脚本
│   ├── timeseriesgym/
│   └── tsb_ad/
├── tasks/                          # 标准化时序任务集市（直接可被 harbor run -p ./tasks 驱动）
│   ├── fcst_demo_synth_24h/        # 标杆模板 1：Offline Code 预测任务（含 eval-sidecar）
│   └── rca_demo_microservice/      # 标杆模板 2：Interactive Agent RCA 任务（含 MCP sidecar）
└── docs/
    ├── PROTOCOL.md                 # 任务与评测协议规范
    └── HARBOR_RESEARCH.md          # 本文档
```

---

## 六、下一步应该怎么做？（分阶段可执行 Roadmap）

不要一上来同时铺开 GPU、树搜索、真实 Live Testbed 和 50 个任务。严格按以下 **4 个里程碑** 逐个打穿，每一步都有可运行、可展示的里程碑交付：

### Phase 0（半天）：本地摸清原版 Harbor 实物
1. 本地安装 Harbor：`uv tool install harbor`（或项目 venv 内 `pip install harbor`），确认本地 Docker 正常。
2. 用 `harbor tasks create` 或跑一个最简单的本地任务（`harbor run -t ... -a oracle`），亲眼验证 `jobs/` 输出目录、`result.json`、`trajectory.json`（ATIF）、`reward.txt` 和 `harbor view ./jobs`。
3. 重点实测确认本地版本 Harbor 的两个关键特性：`verifier.environment_mode = "separate"` 以及 `docker-compose.yaml` + `[[environment.mcp_servers]]` 的实际运行表现。

### Phase 1（2~3 天）：跑通“双模板最小闭环 MVP”（立刻可以找导师对齐！）
在 `GymTS` 仓库内搭建最小骨架并只做 **2 个标杆样例任务**：
1. **样例 1（Code 类标杆）**：一个轻量纯 CPU 多变量时序预测任务（`fcst_demo_synth_24h`）：
   - 带 `eval-sidecar`（支持 Agent 反复提交拿 Dev Reward）；
   - 带 `gymts.verifiers.code_offline`（滚动回测 + 因果金丝雀测试 + 双基线平滑 Reward）；
   - 跑通 `harbor run -t tasks/fcst_demo_synth_24h -a oracle`（得分 $\ge 0.75$）和红队恶意泄漏模型（得分 `0.0`）。
2. **样例 2（Agent 交互类标杆）**：一个轻量时序 RCA 排障任务（`rca_demo_microservice`）：
   - 用 `docker-compose.yaml` 启动一个极简 MCP Sidecar（内置录制好的多服务指标/日志/调用链切片，暴露 `query_metrics` / `query_logs` / `get_topology`）；
   - Agent 多轮交互定位根因并交付 `/workspace/report.json`，Verifier 计算根因准确率与证据分；
   - 跑通 `harbor run -t tasks/rca_demo_microservice -a oracle` + 1 个真实 LLM Agent，并用 `harbor view` 现场展示完整 ATIF 轨迹！

### Phase 2（1 周）：固化协议、CI 门禁与任务众包扩张
1. 将 [PROTOCOL.md](file:///Users/jurmean/Workspace/Gemini_work/GymTS/docs/PROTOCOL.md) 升级至 **v0.2**（正式纳入 Code 离线 / Code 在线回放 / Interactive Agent 三类模板规范）。
2. 补齐 `gymts new-task` 脚手架与 `gymts validate-task` 自动门禁（校验 Schema、断网、Oracle 通过、红队反作弊拦截、耗时预算）。
3. 写 1~2 个外部数据集 Adapter（例如接入公开时序预测集与异常检测集），并把 `PROTOCOL.md` + 两个模板发给组里同学并行往 `tasks/` 填任务。

### Phase 3（第 2~3 周）：接通上层价值（树搜索 + SkyRL RL 训练 + Live 网关）
- **偏算法交付/打榜方向**：在 `src/gymts/agents/tree_search.py` 实现 `BaseAgent` 树形迭代搜索，在样例任务上对比“单链 Agent vs 树搜索 Agent”的涨点；
- **偏 Agentic RL 方向**：直接用 `SkyRL` 的 `skyrl.integration.harbor` 加载 `tier:rl-fast` 任务池跑通小规模 GRPO 验证闭环；
- **偏在线测试床方向**：落地 `replay_gateway.py`，先跑通确定性回放模式，再对接真实的 Live Testbed 影子流量接口。
