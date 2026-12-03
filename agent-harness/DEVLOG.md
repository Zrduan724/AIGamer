# Agent Harness 开发日志

> 项目依据：`docs/agent_harness_research_project_v2.html`（Agent Harness Research Project v0.2）及 `docs/system_one_game_controller.html`（Dynamic Visual Controller v0.1）
> 工作目录：`agent-harness/`
> 启动日期：2026-12-02

---

## 2026-12-02 · 项目理解与架构规划

### 1. 设计方案核心要点提炼
- **微内核与领域解耦**：`core/`、`models/`、`tools/`、`storage/` 保持完全领域无关；游戏专属的 `env/`（ADB/高速截帧）、`perception/`（Observation & Grounding）、`controller/`（System One Dynamic Visual Controller & 两档终止验证）、`policies/`（视觉滑窗策略、高危操作拦截）全部内聚于 `domains/game/`。
- **八大核心模块**：
  1. `Agent Loop`（异步主循环，预算守卫 + 级联取消 + 嵌套 Span）
  2. `Model Adapter`（原生多模态图文消息、Tool Calling、Pydantic 结构化输出、Usage/Cost 统计）
  3. `Tool Runtime`（Schema 校验、三类错误语义、权限护栏、超时退避与取消透传）
  4. `Context Engine`（静态前缀缓存友好布局、视觉滑窗原图限幅、历史裁剪/摘要与子循环噪音隔离）
  5. `Session & State`（事件轨迹、模型可见上下文、任务运行态与 SQLite 断点恢复）
  6. `SubLoop & Controller Runtime`（通用子循环协议 + 游戏 Dynamic Visual Controller + Tier 1 确定性 / Tier 2 VLM 两档终止验证）
  7. `Event & Trace`（`trace_id / span_id / parent_span_id` JSONL 事件流 + SHA-256 Blob Store + 静态单文件 HTML Trace Viewer）
  8. `Memory`（工作记忆、跨任务经验、游戏界面知识库、版本化 Controller Library）
- **七阶段路线全覆盖**：
  - Phase 1: Minimal Core（异步 Loop、Model Adapter、Tool Runtime、Budget/Cancellation、Span Trace）
  - Phase 2: Game Env & Visual Baseline（高速截帧抽象 + ADB + SimulatedGameEnv、Observation & Grounding、2-3 帧视觉滑窗、静态 HTML Trace Viewer）
  - Phase 3: Dynamic Visual Controller（`SubLoop` 协议、Controller Spec YAML/Pydantic、System One Decision Model、Tier 1/Tier 2 Verifier、24 帧离线单步回归集、Navigate POC 对比）
  - Phase 4: Context Engineering（多策略可插拔 ContextEngine、Token 增长曲线分析、Prompt Cache 命中率观测、长程摘要压缩）
  - Phase 5: Session & Memory（SQLite Session Store 断点续跑、Memory Interface、版本化 Controller Library）
  - Phase 6: Evaluation & Feedback（批量回放、自动失败归因、A/B 策略对比与评测报告生成）
  - Phase 7: Generalization（Coding Domain 接入，零改动 `core/loop.py` 复用全部核心设施）

### 2. 环境初始化决策
- 检测到系统已安装 `Python 3.14.7`、`uv 0.10.0` 及 `adb 1.0.41`。
- 使用 `uv venv --python 3.14` 创建独立虚拟环境，安装 `pydantic`、`pillow`、`pyyaml`、`pytest`、`pytest-asyncio`。
- 模型层默认提供 `MockModelAdapter`（可编程剧本与规则推理，支持零 API Key 本地端到端运行与确定性回归测试）以及可选的 `OpenAIModelAdapter` / `AnthropicModelAdapter`（依赖官方 SDK，环境变量驱动）。
- 游戏环境层同时提供真实 `AndroidEnv`（ADB + scrcpy/minicap/adb screencap 延迟监测）和可视觉渲染的 `SimulatedIdleGameEnv`（用 Pillow 实时绘制 720×1280 挂机手游多界面地图、建筑、联盟、弹窗、充值确认框等真实 PNG 帧，用于本地无真机也能完整运行视觉定位、Trace 回放与 A/B 对比实验）。

---

## 2026-12-02 · 分阶段实现记录

### Phase 1 · Minimal Core（微内核、工具运行时、预算取消与嵌套 Span）
- `core/config.py`：集中管理 `BudgetConfig`、`ContextConfig`、`StorageConfig` 与 `HarnessConfig`。
- `core/budget.py`：实现 `Budget`（步数 / 墙钟 / Token / USD 费用四维守卫 + `child_budget` 子循环切分）与层级 `CancellationToken`（`parent -> child` 级联取消）。
- `core/events.py`：实现 `EventTracer` 与 `SpanContext`，输出符合文档 Section 06 结构的扁平 JSONL 事件（`trace_id` / `span_id` / `parent_span_id` / `ts` / `type`）。
- `models/base.py` & `models/llm/`：定义原生多模态 `Message` / `ContentPart` / `ToolCallRequest` / `ModelAdapter`（含 `generate_structured` Pydantic 校验），实现 `ScriptedModelAdapter`（带 Prompt Cache 前缀命中模拟与费用核算）及 `OpenAIModelAdapter`。
- `tools/`：实现 `ToolRegistry`（按字母排序 Schema 保证 Prompt Prefix 稳定）、`ToolErrorKind`（`validation` / `transient` / `fatal` 三类语义）、`PermissionPolicy`（前置规则与人工确认回调）与 `ToolRuntime`（校验 → 护栏 → 超时/取消竞争 → 瞬态退避重试）。
- `core/session.py`、`core/context.py`、`core/subloop.py`、`core/loop.py`、`core/domain.py`：完成最小异步 `run_agent`、通用 `run_subloop` 协议和 `DomainExtension` 显式注册接口。

### Phase 2 · Storage、Game Env、Perception & HTML Trace Viewer
- `storage/blob_store.py`：SHA-256 前 16 位内容寻址 PNG 存储（`blobs/<hash>.png`），避免大体积图片污染 JSONL。
- `storage/trace_store.py`：追加式 `JsonlTraceSink` 与 trace 读取器。
- `domains/game/env/capture.py` & `android.py`：实现 `FrameCaptureBackend`（`AdbScreencapBackend` + `ScrcpyStreamCaptureBackend` 占位回退）、`AndroidEnv` 与 720×1280 Pillow 实时渲染的 `SimulatedIdleGameEnv`（5 扇区世界地图、联盟/邮件/商城/任务界面、限时广告弹窗、充值/分解高危按钮）。
- `domains/game/perception/`：实现 `Observation`、`CandidateTarget` 与 `PerceptionPipeline`，显式解耦动作意图与像素坐标定位。
- `domains/game/tools/atomic.py`：实现 `observe` / `click` / `swipe` / `wait`，动作执行后自动附带最新 `Observation` 与 `screenshot_ref`。
- `domains/game/policies/rules.py`：实现游戏高危操作拦截规则（覆盖 `target_id`、文本关键字与坐标命中的 `[RISK:recharge|dismantle|rare_currency]` 元素）及 `GameVisualWindowTransform`。
- `evals/trace_viewer.py`：单文件静态 HTML 时间线回放器，按嵌套 Span 缩进展示每步事件、耗时 Chip、Payload JSON 与 Base64 内嵌截帧，支持按事件类型过滤。

### Phase 3 · Dynamic Visual Controller 与 24 帧离线单步回归
- `domains/game/controller/specification.py`：实现 YAML/Pydantic 双向解析的 `ControllerSpecification`，由工程侧硬约束 `HARD_MAX_STEPS_CAP=60` / `HARD_TIMEOUT_CAP_S=180s` 和动作白名单。
- `domains/game/controller/decision_model.py`：实现 `DecisionModel` 抽象、`HeuristicFastDecisionModel`（有界搜索、边缘折返、弹窗安全关闭、候选项选择）与 `VlmDecisionModel`（快速多模态 VLM 适配）。
- `domains/game/controller/verifier.py`：实现 `TwoTierVerifier`（Tier 1 OCR/屏幕状态/状态标记确定性校验优先，Tier 2 轻量 VLM 复核兜底，拦截模型虚假 `done`）。
- `domains/game/controller/visual.py`：实现 `DynamicVisualController(SubLoopExecutor)`，包含动作白名单校验、高危元素二次护栏、状态指纹卡死检测（`max_no_progress_steps`）与 2-状态往返震荡检测。
- `domains/game/tools/visual_controller_tool.py`：将视觉控制器封装为普通工具 `run_visual_controller`，支持从 SQLite Controller Library 复用已验证规格并在成功后版本化沉淀。
- `evals/offline_frames/dataset.py`：生成 24 帧覆盖导航、签到、邮件、弹窗、误入界面、边界折返的静态离线回归集，实测 System One 单步准确率 **24/24 (100%)**，P50 决策延迟 15ms。

### Phase 4 & 5 · Context Engineering、SQLite Session Resume & Controller Library
- `core/context.py`：实现固定静态前缀（`cache_control="ephemeral"`）、视觉滑窗（默认仅保留近 2–3 帧原图，历史帧折叠为 `screenshot_ref` 文本占位）与有界长程历史摘要压缩，52 步长程压测下原图帧数严格 ≤ 2、输入 Token 平稳受控、Prompt Cache 命中 50+ 次。
- `storage/session_store.py`：实现 SQLite 持久化（`sessions` 断点续跑表、`memory_entries` 分层记忆表、`controller_specs` 版本化控制器规格表）及 `SqliteMemoryProvider`。

### Phase 6 & 7 · Evaluation Pipeline 与 Coding Domain 通用性验证
- `evals/runner.py`：实现 Navigate POC A/B 对比（Pure System Two vs Dual-System）及基于 Trace 的自动失败归因（`grounding_error` / `decision_error` / `popup_blocked` / `verification_mismatch` / `permission_denied` / `budget_or_timeout`）。
- `domains/coding/domain.py`：接入 `read_file` / `write_file` / `list_dir` / `run_shell` 与 `coding_dangerous_shell_guard`（拦截 `rm -rf` 等高危命令），**零改动 `core/loop.py`** 跑通端到端编码任务。
- `interfaces/cli.py` & `main.py`：提供 `run-game`、`run-coding`、`eval-offline`、`eval-poc`、`view-trace` 五个 CLI 子命令。

---

## 2026-12-02 · 调试中发现与修复的问题

1. **Pydantic `ToolContext` 深拷贝隔离 `session_state`**
   - 现象：`observe` 写入 `ctx.session_state["last_observation"]` 后，下一次 `click(x, y)` 的高危坐标护栏读取不到 `last_observation`。
   - 根因：Pydantic v2 `BaseModel` 在实例化 `ToolContext` 时对传入的 `dict` 做了浅拷贝，导致 `ctx.session_state` 与外部传入的 `session.state` 断开引用。
   - 修复：将 `ToolContext` 改为标准 `@dataclass`，保持对 `session.state` 的原地可变引用；修复后基于坐标的高危点击（充值 648）被 `game_high_risk_ui_guard` 准确拦截。
2. **长程历史压缩摘要随步数线性膨胀**
   - 现象：52 步长程测试中 `default_event_summarizer` 逐条拼接所有历史事件，导致后期输入 Token 仍线性增长。
   - 修复：将压缩器改为有界聚合摘要（统计工具调用次数 + 仅保留关键错误与最近 4 条结果，上限 8 行），确保 50+ 步长程任务输入 Token 保持平稳。
3. **Pure System Two 基准脚本误匹配历史动作文本中的 `btn_close_popup`**
   - 现象：关闭弹窗后工具返回以 `Executed click(590,375) (btn_close_popup...)` 开头，脚本用全文子串判断误以为弹窗仍在。
   - 修复：在 `evals/runner.py` 中仅解析最新 `Observation` 的 `Interactive candidates:` 段落进行候选判断。

---

## 2026-12-02 · 最终验收结果

### 1. 自动化测试（`pytest -v`）
- **10 / 10 全部通过**（耗时 8.15s），覆盖 Phase 1–7 全部验收条件。

### 2. Phase 3 离线单步回归（`main.py eval-offline --rebuild`）
- 总帧数：24 帧，通过：24 帧，准确率：**100.0%**，P50 延迟：15ms，P95 延迟：16ms。

### 3. Phase 6 Navigate POC A/B 实测对比（`main.py eval-poc`）
| 指标 | Pure System Two 基线 | Dual-System (Visual Controller) | 对比变化 |
| --- | --- | --- | --- |
| 任务成功率（3 场景含弹窗） | 100% | 100% | 持平 |
| 平均墙钟耗时 | 1041.0 ms | 482.3 ms | **2.16× 加速** |
| 平均 System Two 调用次数 | 7.33 次 | 2.00 次 | **降低 72.7%** |
| 平均 System One 子循环步数 | 0 步 | 6.33 步 | 局部闭环接管 |
| 累计模型费用（USD） | $0.092459 | $0.012198 | **节省 86.8%** |
| 单轮上下文最大原图帧数 | 3 帧 | 1 帧 | 视觉噪音隔离 |

### 4. 生成产物
- Trace JSONL：`runs/traces/*.jsonl`、`runs/eval_poc/traces/*.jsonl`
- 静态 HTML 回放报告：`runs/reports/*.html`、`runs/eval_poc/reports/*.html`
- 离线帧回归集：`evals/offline_frames/generated/dataset.json` 及 `blobs/`
- SQLite 状态与控制器库：`runs/harness.db`、`runs/eval_poc/eval.db`

