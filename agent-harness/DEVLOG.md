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





