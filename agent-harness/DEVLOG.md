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

---

## 2026-12-04 · System One 架构升级：S1-A 战术大脑 + S1-B 肌肉反射双层闭环

### 1. 改造目标与设计决策
- **核心问题**：旧架构将 `NavigationController`、`GuiController` 与 `WaypointWalkController` 割裂为互相独立的工具，导致 System Two 必须微操单段直线坐标，每次拾取或弹出「恭喜获得」都中断返回 S2。
- **新架构（S2 战略 -> S1-A 战术大脑 -> S1-B 肌肉小脑）**：
  1. **S1-B 肌肉反射层（`WaypointWalkController`）**：升级支持多点折线队列（`waypoints`）、连续 2D 光流里程计重算朝向、撞墙自动局部侧滑脱困（`±48°` 试探）以及 `<90ms` 弹窗急停。
  2. **S1-A 可插拔战术策略层（`TacticalPolicy` + `JevTacticalPolicy`）**：定义引擎无关的 `TacticalPolicy` 协议，首版基于 `JevDecisionClient.decide_tactical`（单次并行 Fan-out 输出 Choice + Explore Direction + Noul + Target/Popup Box），后续可无缝切换至轻量 Fast VLM 策略。
  3. **统一闭环控制器（`TacticalController`）**：内嵌短时战术记忆（`LocalTaskMemory`：已走位移、受阻方向 TTL、连续停滞计数与动作轨迹），采用积极推进策略（低置信度 `escalate` 先转未阻塞探索，走路遇奖励/剧情弹窗在 S1 内部闭环清掉后继续任务），仅在任务达成或确认真困境时交回 S2。
  4. **极简对外工具面与历史清理**：对外给 System Two 收敛为单一任务级委托工具 `delegate_task`（搭配 `observe_screen` / `update_plan` / `atomic_*` 逃生舱），直接移除旧版 `nav_controller.py`、`gui_controller.py`、`workflows/orchestrator.py`、`clinic_topology.yaml` 及对应遗留脚本与测试。

### 2. 验证结果
- `pytest -v`：**39 / 39 全部通过**（含新增的折线导航、墙面侧滑恢复、S1-A+S1-B 弹窗内联恢复、可插拔策略协议、积极探索防误升级与 4 层记忆端到端测试）。

---

## 2026-12-04 · Jev 输入审计与控制变量复测（排除输入因素）

### 1. 审计发现与 4 项输入/反馈修复
在 `sess_a098ad4b1a`（4 个空间任务全部耗时 30–36s 超时/卡死）后，对 `jev_client.py`、`tactical_policy.py`、`tactical_controller.py`、`waypoint_controller.py` 做了全链路输入审计，补齐 4 项关键缺失：
1. **双图前后对比输入（`start_screen` + `screen`）**：在 `LocalTaskMemory` 保存任务首帧干净截图，第 2 步起随 `assets` 一并送入 Jev，并在 `action` / `goal_completed` 中明确要求对比起止帧变化（铜币堆消失、顶部铜币增长、角色到位）。
2. **干净帧与罗盘帧分离 + 修复 `avatar_center_norm`**：`screen` 仅传无罗盘遮挡的干净帧（当 S2 指令含归一化坐标时叠加轻网格）；`compass_screen` 独立传给 `explore_direction` 且圆心绑定 `task.avatar_center_norm`。
3. **全问题注入 `hint` 与 `tactical_memory`**：补齐 `goal_completed`、`target_visible`、`target_box`、`explore_direction` 的提示词上下文，并在 `tactical_memory` 中新增 `last_step_moved` 与 `net_displacement_dist_px`。
4. **修复两处假反馈 Bug**：
   - `waypoint_controller.py` 在 `waypoint_time_cap` 超时且净位移极小时返回 `obstacle_blocked_time_cap` 阻塞状态，不再误记为 `subactions_completed`。
   - `tactical_controller.py` 撞墙时同时屏蔽真实撞墙角度扇区与下发的预期探索方向（修复 `move_SW` 撞墙仅标红 `move_S` 的死循环）。

### 2. 实机对比结果（华为 `TAS-AN00`，同一 4 段诊所任务）
- 自动化回归：`pytest -q` **41 / 41 全部通过**（9.63s）。
- 真机复测 `sess_838ba5c19f` vs 修复前基线 `sess_a098ad4b1a`：
  - **端到端总耗时**：`229.5s -> 82.1s`（**2.8× 加速**）
  - **System Two 规划步数**：`10 步 -> 6 步`
  - **空间子任务全部自主判定 `done` 退出**：
    - 走廊收铜币：`32.6s + 30.3s + 36.1s`（3 次超时/卡死）→ **1 次调用 6 步 / 10.6s 自主 `done`**（含内联关闭 2 个弹窗，铜币 `46.7K -> 46.8K`）
    - 前往招募栏停留：`32.4s`（撞墙 5 次 escalate）→ **1 次调用 4 步 / 7.9s 自主 `done`**（含收铜币 `46.8K -> 46.9K`、内联关弹窗，精准停在 `0/15` 招募公告牌前）
    - 返回主城：`2.8s` → `3.1s`（3 步自主 `done`）
  - 仅剩 1 处极小阈值边界：Step 2 点击诊所进入时因弹窗阻挡分略高（`popup_blocking_prob`）触发一次早退，S2 下一步即继续完成（下一轮微调阈值即可消除）。

---

## 2026-12-04 · 10 分钟连续自主游玩实机压测与长程上下文修复

### 1. 长程压测暴露的框架级 Bug 及修复
首次 10 分钟实测（`sess_0c72614cbd`）在运行到第 14 步（约 166s）触发上下文压缩时抛出 `HTTP 400: contents[0].parts[0].function_response.name: [REQUIRED_FIELD_MISSING]`：
- **根因**：`core/context.py` 在 `len(raw_events) > compact_threshold_messages` 切片截断时，切点恰好落在 `assistant(tool_use)` 与 `tool(tool_result)` 之间，产生了孤立的 `tool_result`。
- **双层修复**：
  1. `core/context.py`：压缩切点向后跳过所有前导 `tool_result`，确保保留窗口内每条 `tool_result` 都有对应的前置 `tool_use`。
  2. `models/llm/anthropic_adapter.py`：序列化时校验 `seen_tool_use_ids`，任何未配对的历史 `tool_result` 自动降级为纯用户文本块。
- **同步增强**：在 `core/loop.py` 和 `scripts/run_autonomous_agent.py` 新增 `--min-duration` 持续游玩守卫；在 `tactical_policy.py` 将 `done` 的弹窗容忍上限对齐 `popup_prob_threshold`（0.72）。
- 回归测试：`pytest -q` **42 / 42 全部通过**。

### 2. 10 分钟连续实机压测结果（`sess_1c0160f919`，华为 `TAS-AN00`）
- **持续运行**：**726.5 秒（12 分 6 秒）零崩溃**，共执行 **43 步 S2 规划**，录制 **10,831 帧（15 fps）**。
- **Token 稳定性验证**：从 Step 08 起触发历史压缩后，单步输入 Token 稳定锁死在 **14.1K–15.2K**（Step 08 `15.6K` → Step 43 `14.6K`，无线性膨胀），总输入 `563.5K`、缓存命中 `44.6K`。
- **真实游戏流程推进**：
  1. 从英雄界面退出回主城，读取顶部主线「解锁病房，提升星级 16/17」并自动寻路进入诊所。
  2. 沿走廊清铜币、定位未建造病房施工区、站上传送点完成资源投入，**成功解锁新病房、达成 17 星**。
  3. 自动关闭瘟疫医生剧情对话，点击右下角红点「星级」领取 **17 星里程碑奖励（「教堂等级上限提升至 3 级」）**，再关闭建筑师沃尔特剧情对话。
  4. 切换至下一主线任务「招募幸存者 0/1」，持续收集诊所铜币（**`46.9K -> 49.4K`**，净增 `+2.5K`）。
- **后半段暴露的真实瓶颈（供下阶段优化）**：
  1. **精确踩点（招募圆圈）**：S1-B 缺乏持续驻留/微调踩点动作，在招募圆圈旁反复穿行或被隔断卡住，未能触发「招募幸存者 0/1」完成。
  2. **UI 任务 `popup_blocking_prob` 误判**：打开星级弹窗/提示面板时，`auto_dismiss_popups=True` 会把当前要交互的目标面板本身误判为弹窗去关闭。
  3. **S2 对「白点寻路指引」与「真实自动寻路」混淆**：点击任务横幅后游戏只在地面画白色虚线路径，S2 误以为角色会自动走到位并多次 `atomic_wait`。

---

## 2026-12-04 · 3 项实战瓶颈专项优化与实机复测

### 1. 针对 10 分钟压测瓶颈的代码优化
1. **UI 目标面板优先于 `popup_blocking` 误关闭（`domains/game/controller/tactical_policy.py`）**：
   - 在 `JevTacticalPolicy.decide()` 中新增最高优先级分支（Step 0）：当 `mode == "ui"` 且请求的目标按钮清晰可见（`tap_target & target_visible_prob >= 0.45` 或 `target_visible_prob >= 0.65 & box.confidence >= 0.55`）时，直接执行 `jev_ui_target_priority_tap`，优先点击面板内目标按钮。
   - 在 `done` 判定中允许 `mode == "ui"` 下已完成至少 1 次点击且 `action == "done"`（`conf >= 0.50`）直接收尾，避免打开目标弹窗后因 `popup_blocking_prob` 升高被反手关掉。
2. **地面触发圈精准踩点与驻留（`tactical_controller.py`、`tactical_policy.py`、`controller_tools.py`）**：
   - `delegate_task` 与 `TacticalTaskSpec` 新增 `dwell_seconds` 参数（0–6s），在初始折线或目标点到位后驻留指定时长以触发招募圈/建造圈进度条。
   - 修复 `already_at_waypoint`（`traveled=0.0px`）被误判为卡死的 Bug：已站在目标圈上时直接执行驻留（`max(1.2s, dwell_seconds)`）并记为进展。
   - 角色行走位移 `>= 60px`（镜头重回中心）后自动将角落偏移的 `avatar_center_norm` 重置为 `(0.50, 0.50)`，消除后续罗盘方向偏移。
   - **复测中顺手根除的连带 Bug**：`tactical_controller.py` 初始折线快路径现仅在 `mode != "ui"` 时触发，避免 S2 在纯 UI 点击任务中误传 `waypoints` 导致 S1-B 额外执行 14 步空摇杆拖拽。
3. **白点虚线引导与踩点策略沉淀（`last_asylum.yaml`、`prompts.py`）**：
   - 在 `last_asylum.yaml` 和 S2 系统提示中明确标注：诊所内点击顶部任务横幅只画白点指引线（不会自动寻路），必须立即用 `delegate_task(mode="spatial")` 沿白点行走并在触发圈上设置 `dwell_seconds=2.0..2.5`、单段精准停圈。

### 2. 单元测试与实机复测结果（华为 `TAS-AN00`）
- **单元测试**：`pytest -q` **47 / 47 全部通过**（新增 5 条回归用例覆盖 UI 目标优先点击、UI `done` 放行、`already_at_waypoint` 驻留、`avatar_center_norm` 自动回中及 `mode="ui"` 屏蔽误传 `waypoints`）。
- **实机复测 1（`sess_1bc25f7638`，诊所招募突破）**：
  - Step 2 沿白点下发 `dwell_seconds=2.5` 走到左下角招募圈，**一次性成功触发「招募幸存者 0/1」弹窗**，彻底攻克 10 分钟压测后半段卡关问题。
  - Step 3–6 通过 `jev_ui_target_priority_tap` 连续点击弹窗内黄色「招募」招募幸存者沃克、领取「希望之火」章节绿色「领取」与「恭喜获得」关闭，无一次把目标面板误关；全程 **0 次白点 `atomic_wait` 误等**。
  - 中段触发游戏侧强制新手引导软锁（伐木场升级前置需教堂 Lv.3，但新手手指锁死升级按钮），也借此暴露并修复了上述 `mode="ui"` 误跑 `initial_polyline` 的 Bug。
- **实机复测 2（`sess_8b7d3cd004`，修复后重启游戏连续 237s / 25 步主线推进）**：
  - 全程 0 次 UI 模式误跑摇杆，纯 UI 委托平均 **2 步 / 1.6–1.7s 一次过**。
  - 连续自主推进 **5 个主线章节节点**：
    1. 派遣幸存者到伐木场（`2/3 -> 3/3`）并领取奖励；
    2. 派遣幸存者到农场并领取奖励（战力 `+1600`）；
    3. 升级教堂至 **Lv.3** 并领取奖励；
    4. 自动点过希莉亚与瘟疫医生多段剧情对话 + 鼠群战斗过场动画；
    5. 通过左下角铁锤菜单新建/重建**建筑工棚**，推进至下一主线「药园升至 2 级」。

---

## 2026-12-08 · 全仓审计与架构清理（退役旧 POC、修复一致性 Bug、轻量 Trace Inspector）

### 1. 审计修复的 Bug 与一致性问题
- **`core/loop.py`**：修复读取 `sash_working_state` 时仅检查 `dict` 导致 `WorkingState` 实例下未完成计划兜底失效的 Bug。
- **`domains/game/controller/tactical_controller.py`**：
  - 修复 `_step_walk` 正常推进腿提前 `return` 漏记 `_record_step` 遥测的 Bug。
  - 修复 `step()` 每次画面结构变化覆盖 `start_frame_jpeg` 导致 `check_condition` 丢失初始对比锚点的 Bug。
  - 补齐 `initial_polyline` 弹窗中断及 `risky_target_blocked` / `click_to_move_suspected` / `two_strike_obstacle_limit` 的 `timings_ms`、`frame_ref` 与 `jev` 遥测。
- **`domains/game/controller/tactical_policy.py`**：调整 `resolved_skill()` 判断顺序，确保 `mode="ui"` 不受误传 `waypoints` 劫持。
- **`domains/game/memory/sash_memory.py`**：修正 `active_segment_start_event_idx` 包含事件 0 时重复拼接初始用户消息的问题；移除 `recent_frame_hashes` 死字段。
- **`domains/game/tools/controller_tools.py`**：修复未初始化屏幕尺寸下的 `tap_ui`/`atomic_swipe` 零尺寸计算与边界钳位；场景探针不再绑定 `blob_store` 存在；修正 `TransientWindowSampler` 抽稀切片下标。
- **`evals/trace_inspector.py`**：修复 SVG 叠加层在 `viewBox="0 0 100 100"` 下的字号与描边放大失真、增加移动端单列响应式布局、补全 `skill`/`completion_checks` 展示，并新增 `--external-assets` 外置相对图片路径模式。

### 2. 退役旧 POC 骨架与残留清理
- 退役早期模拟器 Phase 1–7 遗留文件：`domains/game/domain.py` (`create_game_domain`)、`controller/{decision_model.py, specification.py, verifier.py, visual.py}`、`tools/{visual_controller_tool.py, atomic.py}`、`perception/{grounding.py, observation.py}`、`knowledge/`、`evals/{runner.py, trace_viewer.py, offline_frames/}`，并将核心微内核/长程压缩/权限护栏/断点恢复/Coding 域测试全部迁移到 live 游戏域与通用接口上（`tests/test_harness_all_phases.py`）。
- 清理 `atomic_tap` 重复工具别名、`allow_exploration` / `max_history_messages` 死字段、`TacticalPolicy` / `JevTacticalPolicy` 旧别名与 `scripts/test_device_joystick.py` 硬编码个人视频路径；同步更新 `interfaces/cli.py`、`pyproject.toml` 与 `README.md`。

---

## 2026-12-08 · S2 空间领航 + S1-A 快反守卫职责重构与实机对比

### 1. 代码改动（`tactical_policy.py`、`tactical_controller.py`、`controller_tools.py`、`prompts.py`、`last_asylum.yaml`）
- **修复 `near_pickup` 假完成门禁漏洞**：`box_valid` 提高门槛并强制 `loc.visible_prob >= 0.65` 与 `confidence >= 0.42`；`ever_saw_target_near` 仅在上一拍真实看到目标靠近时置位；持久地面圈（`dwell_seconds > 0`）禁止走“消失即完成”分支。
- **拆分 `walk_waypoints` 与 `walk_to_target`**：
  - 新增 `skill="walk_waypoints"`：由 S2 规划当前屏内可见的安全折线 `waypoints`，S1-B 以 25 Hz 光流闭环执行，S1-A 仅负责行中突发弹窗拦截，不再调用 Jev 盲探方向或乱框目标；
  - 收紧 `walk_to_target` 仅用于视野内可见掉落物拾取，并加入 `max_offscreen_probes=2` 与走廊折返反震荡熔断。
- **单元测试**：`pytest -v` **55 / 55 全部通过**（新增 `walk_waypoints` 弹窗自愈、反震荡早退、`dwell_pad` 防假完成回归用例）。

### 2. 实机对比结果（华为 `TAS-AN00`，任务「招聘一名药膳师」）
- **行为变化**：
  - 修复前（`sess_80ee7a1da6` / `sess_fefc4100d6`）：单次委托在走廊里 `N ↔ S` 震荡或误扎病房 30–75s，或者以 `cond_prob=0.09~0.36` 假完成返回。
  - 重构后（`sess_07eab1261f`，185s / 21 步）：**零假完成、零 S1 盲晃**；每段 `walk_waypoints` 仅 **2.9–5.9s** 精准沿走廊推进（Step 4/5/6/9/10/12/14/17/18 均一步直达），单步撞墙（Step 8）在 **4.3s** 内立刻交回 S2。
- **卡住原因与新发现的物理事实**：抽帧拼接 `sess_07eab1261f.mp4` 镜头平移动画（`6.15s→6.70s`）发现，`药膳厅` 位于 `Ward 3 (3 Lv.2)` 与 `Ward 5` 之间的**上层火把长椅凹室**向西直通的木板房间内（下层 `区域4` / 招募栏旁也有一个火把长椅凹室，但西侧封死）。

---

## 2026-12-08 · 镜头平移向量估算修复与实机复测（`sess_31167d9fe0`）

### 1. 代码改动（`domains/game/tools/controller_tools.py`、`domains/game/profiles/last_asylum.yaml`）
- **`TransientWindowSampler` 改用 0.5x SIFT + 回程稳态等待**：
  - 修复原 `phaseCorrelate` 在快速平移动画帧混叠翻转方向、以及 `settle_seconds=0.75` 时镜头未回吸导致起止帧反转的问题；先 `_wait_out_loading` 并检测 `MAD_vs_pre < 7.5` 等镜头回正，再按峰顶平台切分用 SIFT 计算精确 `pan_vector`（离线校验 `Step5/12/14` 均为真实 `342°~349°` 西北方向，修复了此前误报南方的问题）。
  - 同步修复跨黑屏加载场景下 `loading_ms` 统计（`TransientWindowSampler` 同步追踪黑屏起始时长），单元测试 **56 / 56 全部通过**。
- **`last_asylum.yaml` 地形补充**：明确区分下层 `区域4` 封死凹室与 `Ward 3 / Ward 5` 之间向西进入 `药膳厅` 的上层火把长椅通道。

### 2. 实机复测结果（`sess_31167d9fe0`，191s / 15 步）
- **验证生效**：Step 10 点击左下任务条成功等回镜头并准确输出 `Camera pan vector from avatar -> target: dx=-50px, dy=-159px (North, 342deg)`；Step 14 行走中途出现断网提示框由 S1-A 自动识别并点击恢复。
- **剩余卡点**：本次测试起始时角色正位于下层 `区域4` 北侧长椅死角（正北为 Ward 1 墙体、东侧为主走廊），S2 连续 6 次使用 `atomic_swipe` 拖偏镜头后，仍按 `(0.5, 0.5)` 朝正北撞墙而未先向东绕回中央灰石主走廊，导致限时内未到达 `药膳厅`。

---

## 2026-12-09 · 通用 2D Visual SLAM + A* 寻路架构上线并实机通关「招聘一名药膳师」

### 1. 架构升级（去除硬编码特殊规则，实现通用跨视野寻路）
1. **通用 2D 空间记忆与 A* 规划器（`domains/game/memory/spatial_map.py`）**：
   - 新增 `SpatialMapMemory`：通过 SIFT 特征匹配 + 模板对齐，在场景内持续将实时帧拼接成 2D 世界画布，记录实时 `avatar_xy`、`target_xy`、已走安全轨迹（`trail`）和物理碰撞点（`obstacles`）。
   - 混合占据代价栅格（已走轨迹自由通行 + 真实碰撞障碍硬阻挡 + 视觉边缘/暗色墙体先验 + 未探索前沿代价）+ A* 算法 + Douglas-Peucker 折线简化，自动生成下一段屏幕归一化路标并渲染俯瞰图（`render_birdseye_jpeg()`）。
2. **零丢帧 30fps 镜头轨迹捕捉（`scrcpy_client.py`、`controller_tools.py`）**：
   - `ScrcpyClient` 新增 90 帧轻量环形缓冲（`get_frame_history()`），`TransientWindowSampler` 直接读取全部 30fps 解码帧，彻底消除快镜头平移时的抽帧漏算。
3. **`navigate_to_target` 通用自主寻路技能（`tactical_controller.py`、`tactical_policy.py`、`prompts.py`、`last_asylum.yaml`）**：
   - 新增 `skill="navigate_to_target"`：S2 只需点击任务条（或传目标位移），S1 即可结合 2D SLAM + A* 动态绕墙、穿门、清除突发弹窗、末段 480px 内由 `VisualSensor` 视觉吸附对齐并驻留触发；同时删除 `last_asylum.yaml` 中硬编码的病房号/长椅路线特判规则。

### 2. 单元测试与真机通关实测（`sess_ebbb7199c0`）
- **单元测试**：新增 `tests/test_spatial_map.py`（平移建图 + A* 绕墙闭环物理仿真），全量 **58 / 58 全部通过**。
- **真机实测（华为 `TAS-AN00`，`sess_ebbb7199c0`，全程仅 8 步 / 150.4s，`completed`）**：
  - 起点位于 **Ward 1 病房床边死角**（三面封闭），Step 2 点左下角任务条触发镜头平移并精准将目标钉入 2D 空间地图（`(-358, -446)` 西北方向）。
  - Step 3 调用单次 `delegate_task(skill="navigate_to_target", dwell_seconds=2.5)`：S1 试探病房墙壁并在地图标出障碍后，**全自主向东穿出 Ward 1 房门、沿主走廊北上至上层通道口并西转直入 `药膳厅`**，精准停在 `药膳师 450/450` 地垫上（`dist_px=20.8`）驻留扣费激活，将任务推进至 `(1/1)`。
  - Step 4–7 自动点任务条领取并收取金色奖励卡片，主线顺利推进到「将教堂升级至5级 (4/5)」。

---

## 2026-12-10 · V2 稀疏关键帧位姿图 SLAM + 持久化占据栅格 + 语义地标索引上线

### 1. 第一性原理重构（`domains/game/memory/spatial_map.py`）
- **定位与寻路彻底解耦**：
  1. **视觉定位层（`KeyframeNode` + 2-DoF RANSAC + 线性位姿图平差）**：用形态化静态背景掩码剔除上下 HUD、主角自身与虚拟摇杆圆圈，按 ≥135px 间距维护稀疏关键帧；以抗感知混叠门禁（`inliers >= 18` 且与里程计偏差 `<= 120px`）防止 1/3 号相似病房误闭合，并合成无鬼影的 Voronoi 静态底图。
  2. **持久化占据代价栅格（`free_hits` + `blocked_hits` + `static_wall_cost` + C-Space 膨胀）**：分离记录真实足迹（可覆盖视觉先验）与物理碰撞障碍（后续走通自动衰减），输出红/橙/绿/灰离散栅格图（`render_occupancy_jpeg()`）。
  3. **语义地标索引（`SemanticLandmark` + `register_landmark` / `resolve_landmark`）**：支持在 `update_plan(register_landmarks=...)`、`tap_ui` 预览及 `navigate_to_target` 到达时自动沉淀命名地标坐标。
- **跨局持久化与工具接通（`controller_tools.py`、`tactical_controller.py`、`tactical_policy.py`、`domain.py`、`run_autonomous_agent.py`）**：
  - 按 `(game_id, scene)` 落盘到 `runs/maps/<game_id>/<scene>/`（`meta.json`、`keyframes.npz`、`occupancy.npz`），新 Session 首帧即自动加载并 SIFT 重定位；`delegate_task` 新增 `target_landmark` 参数支持按名 A* 直达。
  - `evals/trace_inspector.py` 面板新增工具附加视觉图画廊，直接内嵌展示瞬态预览、SLAM 静态拼接图与 OccupancyGrid。

### 2. 验证结果
- **单元测试**：`python -m compileall` 零错误，`python -m pytest -q` **60 / 60 全部通过**（新增跨 Session 持久化 + 重定位 + `target_landmark` 按名寻路测试，以及瞬态碰撞衰减测试）。
- **真机录屏离线跨局回放**：用 `sess_ebbb7199c0.mp4` 构建 12 个稀疏关键帧与 3 个回环约束保存后，在新 Session 传入另一天录屏 `sess_07eab1261f` 走廊截图，准确重定位至 `KF#4 (185.3, -33.8)` 并直接生成前往 `药膳厅` 的 A* 第一段路径 `[(0.388, 0.226), (0.308, 0.222)]`。
- **浏览器验证**：Headless Chrome 检查重生成的 `sess_ebbb7199c0_inspector.html?step=2/3`，确认工具附加视觉图（SLAM 鸟瞰图）正常渲染。
- **实机状态说明**：当前 `TAS-AN00` 暂未连接 ADB，待设备连线后即可直接复用持久化地图跑实机。

---

## 2026-12-10（续）· 10 分钟真机连续实测（`sess_f70e358638`）

### 1. 实机推进结果（华为 `TAS-AN00`，`656.9s` / 59 步 S2）
- **`town_overworld`（Step 1–16）**：启动 `教堂` 5 级免费限时升级（10:58，主动避开 38 宝石加速）；同步启动 `农场` 2 级升级并收取 `22.7K` 产出；进入诊所并领取离线收入 1,906 铜币。
- **`clinic_indoor`（Step 17–32）**：诊疗接待台患者、按多段 `walk_waypoints` 沿走廊和上层通道巡检扫铜币（4/5 次 `walk_waypoints` 顺畅执行），8 个关键帧与 107 格 `free_hits` 持久化落盘到 `runs/maps/last_asylum/clinic_indoor/`，未消耗额外宝石后主动点「回城」退出。
- **`town_overworld` 奖励与救援线（Step 33–43）**：开启星级面板领奖、再收农场 `22.9K` 产币；打开「请救救我！」希莉亚救援事件，使用 `1/1` 药剂完成第 1 次治疗推进至 `(2/5)`，点击「立即前往」进入探索地图获取药剂。
- **`exploration_map` + `combat_battle`（Step 44–59）**：跨过外围雾区探索推进，连收宝箱、邀请 No.12 新英雄、打通小队自动战斗（`wait_and_collect` 自动等战并结算），先后完成 `探索 No.11` 与 `探索 No.12 (1/1)`，累计金币由 `58.7K -> 84.6K`、钻石 `484 -> 539`（零误花宝石）。

### 2. 发现的持久化 SLAM 污染问题与根因修复
- **问题定位**：`tap_ui` 在有 `peak` 帧时未先同步场景生命周期，导致点「回城」后 `spatial_map.scene` 滞留在 `clinic_indoor` 并继续接收 `town_overworld` / `exploration_map` 的面板帧；同时将未验证的 `tap_ui.reason` 直接写入了永久地标表。
- **架构级修复（三条不变量）**：
  1. `SpatialMapMemory.sync_scene()` + `is_closed_loop_pan()`：场景迁移前置执行，`is_modal=True`（弹窗期）冻结地图；仅当首尾静态遮罩 MAD `<= 10.5` 且背景 SIFT 位移 `<= 36px`（闭环回弹预览）时才执行 `record_pan_sequence`。
  2. `controller_tools.py`（`handle_observe` / `handle_tap` / `handle_delegate_task`）：统一遵循先同步场景生命周期、再更新地图；移除 `tap_ui` 自动写永久地标逻辑（仅 `update_plan(register_landmarks=...)` 与 `navigate_to_target` 到达终点沉淀）。
- **验证**：清除旧脏地图 `runs/maps/last_asylum/`，新增 `test_tap_ui_scene_isolation_and_closed_loop_pan_invariants`，全量 **61 / 61 通过**；实测历史录屏 `sess_ebbb7199c0` 真实任务平移 `is_closed_loop_pan=True`，`sess_f70e358638` 进诊所/点气泡/用药物/开宝箱全部准确判为 `False`。






