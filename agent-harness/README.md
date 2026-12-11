# Agent Harness

面向真实 Android 手游与多领域任务的双系统 **Agent Harness**：System Two 战略规划 + 4 层 SASH 记忆 + 代码驱动 System One 技能状态机 + `scrcpy` 25 Hz 虚拟摇杆与光流闭环。

## 目录结构

- **微内核 (`core/`)**：`loop.py`、`subloop.py`、`budget.py`、`context.py`、`session.py`、`events.py`、`domain.py`
- **模型适配器 (`models/`)**：`base.py`、`llm/anthropic_adapter.py`、`llm/openai_adapter.py`、`llm/scripted.py`
- **工具运行时 (`tools/`)**：`registry.py`、`runtime.py`、`errors.py`（validation / transient / fatal）、`permissions.py`、`schema.py`
- **游戏域 (`domains/game/`)**：
  - `domain.py` / `profile.py` / `profiles/*.yaml`（可插拔游戏配置：`last_asylum`、`generic`）
  - `controller/`：`tactical_controller.py`（4 种代码技能闭环）、`tactical_policy.py`（`VisualSensor` / `JevVisualSensor`）、`jev_client.py`、`waypoint_controller.py`（25 Hz 摇杆 + LK 光流）
  - `memory/`：`sash_memory.py`（Upper/Lower SASH + Sawtooth 重置 + 感知防卡死）、`topology_memory.py`（场景拓扑 + SQLite 经验回放）
  - `env/`：`scrcpy_client.py`、`joystick_driver.py`、`screen_recorder.py`、`capture.py`、`android.py`
  - `perception/motion.py`、`instructions/prompts.py`、`policies/rules.py`、`tools/controller_tools.py`
- **编程域 (`domains/coding/domain.py`)**：复用同一套 `core/`、`ToolRuntime` 与 `PermissionPolicy`
- **存储与观测 (`storage/`、`evals/`)**：`blob_store.py`、`session_store.py`、`trace_store.py`、`evals/trace_inspector.py`

## 快速运行

```powershell
cd agent-harness

# 1. 运行全量自动化测试
.\.venv\Scripts\python.exe -m pytest -v

# 2. 运行实机自主游戏 Agent（连接 Android 真机 + scrcpy）
.\.venv\Scripts\python.exe scripts/run_autonomous_agent.py `
  --serial XPL4C19B28007420 `
  --profile last_asylum `
  --task "进入诊所收集铜币，处理弹窗后返回主城"

# 3. 也可以通过统一 CLI 入口运行游戏 / 编程域 / 生成 Trace Inspector
.\.venv\Scripts\python.exe main.py run-game --serial XPL4C19B28007420
.\.venv\Scripts\python.exe main.py run-coding
.\.venv\Scripts\python.exe main.py view-trace runs/autonomous_s2 --all --external-assets
```

## 关键环境变量（`agent-harness/.env`）

- `TYPESAFE_API_KEY`：System One Jev API 密钥
- `SYSTEM2_API_KEY` / `SYSTEM2_BASE_URL` / `SYSTEM2_MODEL`：System Two 多模态模型配置

## 开发日志

迭代记录、问题诊断与实机测试结果见 [`DEVLOG.md`](./DEVLOG.md)。
