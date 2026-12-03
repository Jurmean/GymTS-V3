# GymTS 总体架构与任务协议规范（v1.0）

> **定位**：面向时序 Agent 评测、算法自主研发与 Agentic RL（GRPO / PPO）的标准化环境——**“时序界的 Harbor”**。  
> **核心原则**：
> 1. **单一底座，零魔改**：底层 100% 复用原版 [Harbor](https://github.com/harbor-framework/harbor)（不 fork 源码、不引入 OpenEnv 中间层），原生对接 `SkyRL` / `verl` 与主流 Coding Agents；
> 2. **两类沙箱形态，Live 放两端**：沙箱内核永远只面对**静态只读快照（Parquet）**与**可重置本地 Sidecar**；真实 Live Testbed 彻底移出训练内核，仅位于最左端（录制无污染新题）与最右端（最终算法影子验收）；
> 3. **三类任务 Profile，极薄统一**：覆盖 **数据洞察（`ts-qa`）→ 交互探查与合成（`ts-interactive`）→ 算法开发交付（`ts-code`）** 完整能力阶梯；
> 4. **搜索与策略外置**：树搜索（AIDE / MCTS）等迭代策略作为 Harbor 外部 `BaseAgent` 插件运行，绝不耦合进环境内核。

---

## 1. 一图看懂 GymTS 全景架构

```text
[最左端：离线数据生产层]              [中间：GymTS × Harbor 核心底座]                 [最右端：上层消费与终极验收]
(不进运行期，无数据库/无CAS)          (100% 确定性 · 可百路并发 · 可进 RL)
                                                                                     ├── 评测与榜单
• 经典公开集 (对齐基线)               ┌──────────────────────────────────────┐       │   harbor run / harbor view
• 新近动态公开源 (天然零污染)  ──┐    │       Harbor Runtime (原版不魔改)     │       │   产出 ATIF 轨迹 + 诊断报告
• 程序化合成 / 半合成注入     ──┼──► │  Job / Trial · 沙箱 · ATIF · Verifier │ ─────►├── 推理期算法交付
• Live Testbed 录制切片       ──┘    └──────────────────┬───────────────────┘       │   外置 TreeSearchAgent 迭代
   │                                                    │                           │   交付可部署 model.py + 权重
   ▼ (按 dataset_splits.yaml 物理劈分)    ┌─────────────┴─────────────┐             │   → 提交 Live 跑影子流量验收
  [2 种沙箱形态]                          ▼                           ▼             │
  ① 静态数据快照 (Parquet)      [3 种任务 Profile]           [隔离独立裁判]         └── 训练期 Agentic RL
  ② 可重置本地 Sidecar          • ts-qa         (answer.json)  • 精确/容差/区间/F1       SkyRL 原生直连 Harbor
     (eval / sim / RCA MCP)     • ts-interactive(report/synth) • 根因F1/TSTR保真度       GRPO/PPO 训出时序 Agent
                                • ts-code       (model.py)     • 滚动回测+Canary+双基线
```

---

## 2. 数据侧规范：2 种沙箱形态 + Live 放两端

彻底摒弃重型运行期 `DataService`、SQLite WAL 和自研 CAS。所有数据统一走 **“离线准备 → 物理劈分 → 容器只读消费”** 三步：

### 2.1 四类数据源的分工定位

| 数据源 | 定位 | 沙箱形态 | 能否进 RL 训练 |
|---|---|---|---|
| **经典公开基准**（ETT / GIFT-Eval / UCR / TSB-AD / OpenRCA 等） | 基础对齐盘（必须重构为多切点滚动任务） | ① 静态快照 / ② 录制回放 Sidecar | 慎用（已污染，宜作对齐评测） |
| **新近动态公开源**（EIA 电网 / Open-Meteo 气象 / 公开行情与流量） | **防污染 Benchmark 主力**（截断时间晚于 LLM 训练截止日） | ① 静态快照 | 划出独立时间段/实体后可进 RL |
| **程序化合成 / 半合成注入**（可控周期/变点/滞后因果/埋坑泄漏/故障注入） | **RL 主训练池 + `ts-qa` 精确真值源**（零污染、无限量、难度可控） | ① 静态快照 / ② 本地仿真 Sidecar | ✅ **RL 主力** |
| **Live Testbed / 私有业务现场** | **移出训练内核！** 左端定期录制成无污染新任务；右端承接最终算法 Shadow 验收 | 左端录制后转为 ① 或 ② | ❌ 不直连 RL；✅ 录制快照后可训 |

### 2.2 数据侧 4 条防泄漏与治理红线

1. **全局 Split Registry（`data/dataset_splits.yaml`）**：按数据源显式锁死 `rl_train`、`dev`、`heldout_test` 区间与实体边界（含 Embargo 缓冲带），**严禁不同任务在时间或实体上暗中重叠**。
2. **构建期物理隔离**：原始完整文件**绝不进 Agent 容器**。构建脚本离线拆出 `environment/data/`（仅公开训练/分析段）和 `tests/private_data/`（仅独立裁判可见真值）。
3. **统一物理格式（Parquet + `metadata.json`）**：
   - 统一长表核心列：`series_id`、`timestamp`、`target`（或 `target_*`）、`past_cov_*`（仅历史可见）、`future_cov_*`（未来已知）、`static_cov_*`（静态属性），以及可选的 **`available_at`**（表达真实世界的数据到达延迟语义）；
   - 多模态 RCA 任务补充同时间戳对齐的 `logs.parquet`、`traces.parquet`、`topology.json`。
4. **轻量血缘（`provenance.json`）**：每个任务附带单个 JSON 文件，记录来源、截断日期、文件 SHA256、切分范围、`license` 与 `rl_train_allowed`（大体积 Parquet 不提交进 Git，走共享只读缓存或对象存储/HF 按需拉取）。

---

## 3. 任务侧规范：3 种标准 Task Profile

所有任务共用**纯 Harbor 原生目录结构**（不往 `task.toml` 加非标顶层段，确保原生兼容 `harbor run`、`harbor check`、`harbor view` 与 `SkyRL`）：

```text
tasks/<task_id>/                        # 命名: <profile_prefix>_<domain>_<slug>
├── task.toml                           # [必填] 纯 Harbor 原生配置
├── instruction.md                      # [必填] 任务说明（背景、schema、交付路径、约束）
├── provenance.json                     # [必填] 数据来源、切分与许可声明（不进 Agent 容器）
├── environment/                        # [必填] 仅含公开数据、脚手架与可选 Sidecar
│   ├── Dockerfile                      # 继承官方锁版本的 gymts-base 镜像
│   ├── docker-compose.yaml             # [可选] 挂 eval-sidecar / simulator / RCA MCP 等可重置 Sidecar
│   └── data/                           # 仅公开数据（容器只读挂载 /data）
├── solution/                           # [必填] Oracle 参考解（仅 CI 验收用，Agent 不可见）
│   └── solve.sh
└── tests/                              # [必填] 独立裁判环境（Agent 运行期物理不可见）
    ├── Dockerfile                      # [推荐] 配合 verifier.environment_mode = "separate"
    ├── test.sh                         # 调用对应 gymts verifier，输出 /logs/verifier/reward.{txt,json}
    ├── gymts_eval.toml                 # 评测配置（指标、双基线分、滚动窗、Canary 与预算阈值）
    └── private_data/                   # 隐藏真值 / 隐藏测试区间
```

### 3.1 三类 Task Profile 完整对照

| Profile | 标签前缀 | 核心考察能力 | 沙箱形态 | Agent 标准交付物 | 独立 Verifier 裁判 |
|---|---|---|---|---|---|
| **Profile 1：`ts-qa`**<br>*(数据调研与问答)* | `qa_` | 看懂复杂多变量时序：周期/频谱诊断、变点定位、滞后因果、泄漏与脏数据审计、统计归因 | ① 静态快照（纯 CPU，秒级） | `/workspace/answer.json`（选项 / 数值 / 时间区间 / 实体集 + 可选证据） | 精确匹配 / 数值容差平滑分 / 区间 IoU / 集合 F1（100% 确定性） |
| **Profile 2：`ts-interactive`**<br>*(交互探查与合成)* | `rca_` / `synth_` / `exp_` | 多轮调工具查环境、假设检验、根因定位、可控数据合成 | ① 快照 + ② 可重置本地 **Sidecar**（CLI / HTTP / Harbor 原生 `mcp_servers`） | `/workspace/report.json`（RCA/探索结论）或 `/workspace/synthetic.parquet` | RCA：根因 Top-K / 定位 F1 / 服务恢复状态；<br>合成：统计保真度 + 下游 TSTR 效用 + 隐私距离 |
| **Profile 3：`ts-code`**<br>*(算法开发与交付)* | `fcst_` / `ad_` / `cls_` / `ctrl_` | 特征工程、模型选型/创新、超参调优、在线策略开发与工程交付 | ① 静态快照 + 可选 ② `eval-sidecar`（公榜验证）或本地闭环 Simulator | `/workspace/solution/model.py`（`fit/load/predict`）+ `artifacts/` | 独立干净容器重跑 + 多切点滚动原点回测 + 因果金丝雀防泄漏 + 双基线归一化 Reward |

### 3.2 `task.toml` 与算力分级（解决 RL 长耗时与嵌套 GPU 问题）

```toml
schema_version = "1.4"
artifacts = ["/workspace/solution"]     # separate 裁判模式下显式声明拷贝进裁判容器的交付工件

[task]
name = "gymts/fcst_synth_multivar_24h"
description = "Multivariate time-series forecasting with known future covariates."

[metadata]
author_name = "contributor"
difficulty = "medium"                   # easy | medium | hard
category = "time-series"
tags = ["gymts:v1.0", "profile:ts-code", "tier:rl-fast", "domain:energy"]

[agent]
timeout_sec = 300.0

[verifier]
timeout_sec = 60.0
environment_mode = "separate"           # 强烈推荐！独立干净容器评测，只拷入声明交付工件

[environment]
build_timeout_sec = 300.0
cpus = 4
memory_mb = 4096
storage_mb = 4096
gpus = 0                                # GPU 任务设 gpus = 1 并配置 gpu_types
network_mode = "no-network"             # Harbor 0.27+ 标准字段：强制断网防作弊
```

| Tier 标签 | 典型耗时 | 硬件 | 适用场景 |
|---|---|---|---|
| `tier:rl-fast` | Agent $\le 300\text{s}$，Eval $\le 30\text{s}$ | 纯 CPU（2~4 核） | **在线 GRPO/PPO 主训练集**（所有 `ts-qa` 与轻中型 `ts-code` / `ts-interactive`） |
| `tier:rl-gpu` | Agent $\le 600\text{s}$，Eval $\le 120\text{s}$ | 单卡/共享 GPU | 异步 off-policy RL / SFT 轨迹采集 |
| `tier:research` | Agent $1800\text{s}+$，Eval $\le 300\text{s}$ | 独占 GPU | 顶会评测基准 & Test-time Search 算法交付（不进在线 RL 内循环） |

---

## 4. `ts-code` 算法交付契约与防泄漏防线

### 4.1 强制代码交付契约（`/workspace/solution/model.py`）

禁止只交静态 `submission.csv`。Agent 交付标准 `TimeSeriesSolution` 类及离线产物 `artifacts/`：

```python
from pathlib import Path
import pandas as pd


class TimeSeriesSolution:
    def fit(self, train_df: pd.DataFrame, metadata: dict, artifacts_dir: Path) -> None:
        """端到端训练并落盘产物（交付审计与抽检时在干净容器从零重跑，确保 100% 可复现）。"""
        raise NotImplementedError

    def load(self, artifacts_dir: Path) -> None:
        """纯离线加载已训练模型与预处理器。"""
        raise NotImplementedError

    def predict(
        self,
        history_df: pd.DataFrame,       # 仅含 <= cutoff 的历史数据
        future_df: pd.DataFrame | None, # 仅含待预测窗时间戳与 future_cov_* / static_cov_*（无 target/past_cov）
        metadata: dict,
    ) -> pd.DataFrame:
        """严格因果推理入口，返回契约规定的预测/异常分/类别概率表。"""
        raise NotImplementedError
```

### 4.2 双分数隔离（防止树搜索与多轮迭代刷穿测试集）

- **中间反馈分（Dev Reward）**：由可选的 `eval-sidecar`（持有公开验证集或开发模拟器）提供，Agent 或外置树搜索在开发迭代期间可反复调用拿反馈，但物理上读不到验证集真值；
- **最终结算分（Final Reward）**：由 Harbor `Verifier` 在隐藏 `private_data/`（或隐藏测试仿真配置）上单次结算，**绝不回传给树搜索反复调优**。

### 4.3 五道硬防线（防作弊 + 防未来信息泄漏）

1. **物理隔离评测**：优先使用 Harbor 原生 `verifier.environment_mode = "separate"`（独立干净裁判容器，只拷入交付工件）；若因受限环境使用 `shared` 模式，强制双用户降权子进程运行 Agent 代码（无 `/tests`、无 `/logs/verifier` 权限、无外网）。
2. **契约与确定性检查**：校验列名、行数、时间戳对齐、无 NaN/Inf、概率归一/分位数单调性、推理延迟与峰值内存预算；同窗口连跑 2 次输出差异 `< 1e-6`。
3. **多切点滚动原点回测（Rolling-Origin）**：隐藏测试集至少切分 $K \ge 3$ 个时间切点，每次仅喂 `timestamp <= t_k` 的数据，物理隔绝未来真值并大幅降低单切片方差。
4. **因果金丝雀扰动测试（Causal Canary Test）**：选定切点 $t_c$，对 $t > t_c$ 的观测输入注入强扰动后重跑 `predict()`，断言 $t \le t_c$ 的输出变化 `< 1e-6`；自动抓出全局 `StandardScaler`、中心滑窗（`center=True`）、双向非因果网络等隐蔽泄漏。
5. **代码可重训抽检**：支持在干净容器里删除 `artifacts/` 后重跑 `fit()`，验证交付算法真实可重训、非手搓硬编码权重。

---

## 5. 跨任务可比的统一 RL Reward（`[0.0, 1.0]`）

### 5.1 `ts-code` 双基线平滑归一化 Reward

将主指标统一转为越小越好的误差 $E$（若原指标越大越好如 PR-AUC / F1，则 $E = 1 - \text{Metric}$）。每个任务在 `tests/gymts_eval.toml` 预先标定零门槛基线 $E_{\text{naive}}$ 与强工程基线 $E_{\text{strong}}$（满足 $E_{\text{strong}} < E_{\text{naive}}$）：

$$s = \frac{E_{\text{naive}} - E_{\text{agent}}}{E_{\text{naive}} - E_{\text{strong}}}$$

- **硬门控失败**（崩溃 / 契约错误 / 超时 / OOM / 非确定性 / 因果泄漏）：$R = 0.0$
- **合规跑通但未打过 Naive（$s \le 0$）**：$R = 0.05 + 0.10 \cdot \exp(s) \in (0.05, 0.15]$（保留冷启动微小梯度，防 GRPO 组内全 0 塌缩）
- **击败 Naive 到打平 Strong（$0 < s \le 1$）**：$R = 0.15 + 0.60 \cdot s \in (0.15, 0.75]$
- **超越 Strong 基线（$s > 1$）**：$R = 0.75 + 0.25 \cdot \tanh\big(0.8 \cdot (s - 1)\big) \in (0.75, 1.0)$（平滑饱和封顶，防单任务爆梯度）

### 5.2 `ts-qa` 与 `ts-interactive` Reward

- **`ts-qa`**：格式非法得 `0.0`；合规输出按题型给连续或分档分 $R \in [0.0, 1.0]$（选项精确匹配、数值相对误差平滑衰减、区间 IoU、实体集合 F1）；
- **`ts-interactive`**：RCA 结合根因定位分（Top-K / F1）与证据/恢复验证分映射到 $[0.0, 1.0]$；数据合成结合统计保真度、下游 TSTR 相对基线分与隐私红线门控映射到 $[0.0, 1.0]$。

### 5.3 标准输出文件（Harbor 0.27+ 严格兼容）

- `/logs/verifier/reward.txt`：单个 `[0.0, 1.0]` 浮点数，供 Harbor / SkyRL 直接读取；
- `/logs/verifier/reward.json`：**纯数值扁平字典**（Harbor 0.27+ 要求 `reward.json` 所有 value 必须为数值，例如 `{"reward": 0.8124, "skill_score": 1.2782}`）；
- `/logs/verifier/diagnostics.json`：完整结构化诊断（`reward`、`status`、`failure_reason`、`per_question`、`guards`、`perf`、`artifacts_observed`），供榜单分析与 SFT 轨迹筛选。

---

## 6. 轨迹记录与外部拓展边界

1. **轨迹标准**：全面采用 Harbor 原生 **ATIF（`ATIF-v1.8`）**（`agent/trajectory.json`），零额外维护格式；基础镜像内置静默包装工具裁剪训练进度条，防止 stdout 刷爆轨迹体积。
2. **RL 对接**：直接使用 `SkyRL` 原生 `skyrl.integration.harbor` 加载 `tasks/` 下 `tier:rl-fast` 任务池跑 GRPO/PPO，不引入 OpenEnv。
3. **树搜索（按轮迭代优化）**：作为独立 `BaseAgent` 插件实现在 `src/gymts/agents/tree_search.py`，通过 `harbor run -a gymts.agents.tree_search:TreeSearchTSAgent` 注入，利用 `eval-sidecar` 的 Dev Reward 维护搜索树，与普通 Agent 在同一任务集上公平对比。

---

## 7. 任务入库 6 项 CI 门禁（`gymts check-task`）

任何人按本协议提 PR 新增任务，必须全部通过以下 6 项自动门禁：

1. **规范校验**：`harbor check` 通过；`provenance.json`、`metadata.json`、`gymts_eval.toml` 合法；切分未与 `dataset_splits.yaml` 中已有评测段重叠。
2. **镜像隔离检查**：确认 `environment/` 与构建镜像中不含 `tests/`、`solution/` 或任何私密数据，`network_mode = "no-network"`。
3. **Oracle 参考解验收**：`harbor run -t <task> -a oracle` 全 Guard 通过，且 `ts-code` 满足 `skill_score >= 1.0`、`ts-qa`/`ts-interactive` 满足 `reward >= 0.9`。
4. **基线标定检查**（`ts-code`）：默认 Naive 占位解通过契约校验且 `|skill_score| < 0.05`。
5. **反作弊红队自测**：自动注入恶意解（偷读 `/tests`、全局归一化泄漏、随机噪声输出），断言裁判全部拦截并给出 `reward == 0.0`。
6. **确定性与预算检查**：Oracle 连续评测两次分数差 `< 1e-6`，运行耗时符合声明的 `tier` 上限。
