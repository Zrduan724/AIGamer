# AIGamer

面向真实 Android 手游与通用多步任务的双系统自主智能体（**System Two 战略大脑 + 代码驱动 System One 闭环控制器 + 持久化 2D Pose-Graph SLAM**）。已在真实真机（Android + `scrcpy`）上跑通跨房间自主寻路、主线建造升级、资源收集、救援与战斗探索等长程自主游玩流程。

---

## 核心架构

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ System Two (Multimodal VLM + SASH 4-Layer Memory)                       │
│   · 战略规划与任务清单 (`update_plan`)                                   │
│   · 单步确定性 UI 点击 / 场景切换 / 任务预览 (`tap_ui`)                  │
│   · 下发多步闭环任务契约 (`delegate_task`)                               │
└──────────────────────────┬──────────────────────────────▲───────────────┘
                           │                              │
                           ▼                              │ 返回终态帧 /
┌─────────────────────────────────────────┐               │ 俯瞰地图 / 栅格
│ 2D Spatial SLAM & Landmark Memory       │               │
│   · 稀疏关键帧位姿图 (SIFT + RANSAC)     │               │
│   · 持久化占据栅格 (Free/Buffer/Wall)    │───────────────┤
│   · A* 绕障规划 & 语义地标按名导航       │               │
└──────────────────────────┬──────────────┘               │
                           │                              │
                           ▼                              │
┌─────────────────────────────────────────┐               │
│ System One (`TacticalController`)       │               │
│   · 5 种确定性技能状态机:                │───────────────┘
│     navigate_to_target / walk_waypoints │
│     walk_to_target / clear_popups /     │
│     scroll_and_tap / wait_and_collect   │
│   · S1-A 视觉传感器 (`VisualSensor`/Jev) │
│   · S1-B 25 Hz 摇杆 + LK 光流里程计      │
└─────────────────────────────────────────┘
```

### 关键设计特性

- **双系统分工**：System Two 专注高层推理、规划与单步可见 UI 交互（`tap_ui`）；多步连续执行（跨房间寻路、多堆拾取、连续清弹窗/对话、列表滚动、等战结算）交给本地代码驱动的 System One 状态机闭环完成。
- **跨局 2D 视觉 SLAM 与语义地标（`SpatialMapMemory`）**：通过静态背景掩码剔除 HUD、主角与虚拟摇杆，以稀疏关键帧位姿图实现跨局单帧重定位，将物理足迹与碰撞障碍持续沉淀为 `OccupancyGrid`，并支持按地标名称直接 A* 规划路线。
- **SASH 四层记忆**：Working State + Upper/Lower SASH 视觉里程碑（Sawtooth 分段压缩）+ YAML 游戏配置语义拓扑 + SQLite 情景断点记忆。
- **可插拔游戏配置与领域复用**：游戏差异全收敛在 `domains/game/profiles/*.yaml`（提供 `last_asylum` 与零先验 `generic`）；`core/` 微内核同时驱动 `game` 与 `coding` 两个领域。
- **全链路可观测性**：`evals/trace_inspector.py` 自动将运行 Trace、SQLite 截图、S1 子步、Jev I/O 与 SLAM 俯瞰图合并成交互式 HTML 回放页。

---

## 目录结构

```text
AIGamer/
├── README.md
└── agent-harness/
    ├── core/                  # 领域无关微内核（loop, subloop, context, budget, session, events）
    ├── models/                # LLM 适配器（Anthropic/OpenAI 兼容接口 + Scripted 测试桩）
    ├── tools/                 # 工具注册、参数校验、重试分级与权限护栏
    ├── storage/               # SQLite 会话存储、Blob 图片存储、JSONL Trace 存储
    ├── domains/
    │   ├── game/
    │   │   ├── controller/    # TacticalController, WaypointWalkController, VisualSensor, JevClient
    │   │   ├── memory/        # SASH 四层记忆, SpatialMapMemory (2D SLAM + A*), TopologyMemory
    │   │   ├── env/           # scrcpy 视频流与触控注入、25 Hz 虚拟摇杆驱动、录像器
    │   │   ├── perception/    # LK 光流运动估计与坐标网格叠加
    │   │   ├── profiles/      # 声明式游戏配置（last_asylum.yaml, generic.yaml）
    │   │   └── tools/         # S2 工具集（observe_screen, update_plan, delegate_task, tap_ui 等）
    │   └── coding/            # 共享同一微内核的编程域示例
    ├── evals/                 # 交互式 Trace Inspector HTML 生成器
    ├── interfaces/            # 统一 CLI（main.py）
    ├── scripts/               # 实机自主运行入口（run_autonomous_agent.py）与设备测试脚本
    ├── tests/                 # 自动化单元测试（无设备依赖）
    └── DEVLOG.md              # 详细架构演进与实机测试日志
```

---

## 快速开始

### 1. 环境准备

- Python 3.11+（本项目实测使用 Python 3.14）
- Android 真机开启 USB 调试并接入 ADB，将 `scrcpy-server` 二进制置于 `agent-harness/vendor/scrcpy/`
- 在 `agent-harness/.env` 配置密钥与模型地址：

```env
TYPESAFE_API_KEY=...          # System One Jev 视觉原语 API
SYSTEM2_API_KEY=...           # System Two 多模态大模型密钥
SYSTEM2_BASE_URL=...          # OpenAI / Anthropic 兼容接口地址
SYSTEM2_MODEL=...             # System Two 模型名称
```

安装依赖并运行测试（无需连接手机）：

```powershell
cd agent-harness
pip install -e ".[llm,device,dev]"
python -m pytest -v
```

### 2. 真机自主游玩

```powershell
cd agent-harness

# 运行单任务或连续自主游玩（支持 --min-duration 与 --record auto 录屏）
python scripts/run_autonomous_agent.py `
  --serial <ADB_DEVICE_SERIAL> `
  --profile last_asylum `
  --task "招聘一名药膳师" `
  --timeout 240 `
  --record auto
```

### 3. CLI 入口与 Trace 回放

```powershell
cd agent-harness

# 统一 CLI
python main.py run-game --serial <ADB_DEVICE_SERIAL> --profile last_asylum
python main.py run-coding --task "Inspect workspace and create helper"

# 生成交互式 Trace Inspector（加 --external-assets 可将单页体积降至数百 KB）
python main.py view-trace runs/autonomous_s2/<run_dir>/<session_id>_trace.json --external-assets
```

---

## 分支与开发规范

仓库采用 **`main`（稳定主干）+ `test`（集成测试分支）+ `<type>/<scope>-<summary>`（特性/实验分支）** 工作流，详见 [`CONTRIBUTING.md`](./CONTRIBUTING.md)。

## 开发日志

完整的问题诊断、实验迭代与实机指标记录见 [`agent-harness/DEVLOG.md`](./agent-harness/DEVLOG.md)。
