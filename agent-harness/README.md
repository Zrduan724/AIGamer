# Agent Harness Research Project v0.2

自主构建的轻量、可控、领域解耦的 **Agent Harness**，严格按照 `docs/agent_harness_research_project_v2.html` 与 `docs/system_one_game_controller.html` 实现，覆盖从 Phase 1（Minimal Core）到 Phase 7（多领域通用化验证）的完整架构与闭环。

## 架构概览

- **Agent Core（领域无关微内核）**：`core/loop.py`、`core/subloop.py`、`core/budget.py`、`core/context.py`、`core/session.py`、`core/events.py`、`core/domain.py`
- **Unified Model Adapter**：`models/base.py`、`models/llm/scripted.py`、`models/llm/openai_adapter.py`
- **Tool Runtime**：`tools/registry.py`、`tools/runtime.py`、`tools/errors.py`（三类错误语义）、`tools/permissions.py`（权限护栏）
- **Game Domain Extension**：`domains/game/`（`env/`、`perception/`、`controller/`、`tools/`、`policies/`、`instructions/`、`knowledge/`）
- **Coding Domain Extension（Phase 7 验证）**：`domains/coding/domain.py`（零改动 `core/loop.py` 复用同一内核与权限框架）
- **Storage & Observability**：`storage/blob_store.py`、`storage/trace_store.py`、`storage/session_store.py`、`evals/trace_viewer.py`
- **Evaluation & Regression**：`evals/offline_frames/dataset.py`（24 帧静态离线单步回归集）、`evals/runner.py`（Navigate POC A/B 评测 + 自动失败归因）

## 快速运行

```powershell
cd agent-harness

# 1. 运行全量 7 阶段自动化测试
.\.venv\Scripts\python.exe -m pytest -v

# 2. 运行双系统游戏 Agent（带弹窗恢复，并自动生成静态 HTML Trace 回放页）
.\.venv\Scripts\python.exe main.py run-game --mode dual --sector -1 --popup

# 3. 运行 Phase 3 24 帧离线单步回归评测
.\.venv\Scripts\python.exe main.py eval-offline --rebuild

# 4. 运行 Phase 6 Navigate POC A/B 对比（Pure System Two vs Dual-System Visual Controller）
.\.venv\Scripts\python.exe main.py eval-poc

# 5. 运行 Phase 7 第二领域（Coding Domain）验证内核通用性
.\.venv\Scripts\python.exe main.py run-coding
```

## 开发日志

完整实现过程、问题排查与实测数据见 [`DEVLOG.md`](./DEVLOG.md)。
