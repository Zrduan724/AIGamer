# 分支命名与集成工作流规范

本项目采用简洁的 **双常驻分支（`main` + `test`）+ 短生命周期特性分支（`<type>/<scope>-<summary>`）** 工作流。

---

## 一、常驻分支职责

| 分支 | 定位 | 准入规则 |
|---|---|---|
| `main` | 稳定主干 | 仅合入经过测试与（若涉及实机改动）真机验证的变更；`pytest` 必须全绿 |
| `test` | 集成测试分支 | 用于合并多个特性/实验分支进行联调、端到端回归与实机连跑验证；验证稳定后再合入 `main` |

---

## 二、工作分支命名规范

所有日常开发与实验分支从 `main` 拉出，采用全小写 **kebab-case**（仅允许 `a-z`、`0-9`、`-` 和 `/`）：

```text
<type>/<scope>-<summary>
```

### 允许的类型（`<type>`）

| 类型 | 用途 | 示例 |
|---|---|---|
| `feat` | 新功能或新模块 | `feat/slam-pose-graph`、`feat/s1-fast-vlm` |
| `fix` | 明确缺陷修复 | `fix/s1-arrival-gate`、`fix/tap-ui-scene-sync` |
| `refactor` | 结构重构或代码清理 | `refactor/s2-s1-boundary` |
| `exp` | 模型/算法对比实验（可直接丢弃或择优合入） | `exp/s1a-gemini-vs-jev`、`exp/sash-1-milestone` |
| `perf` | 延迟、帧率、耗时或 Token 优化 | `perf/s2-http-keepalive` |
| `eval` | 探针测试集与 Trace 可视化增强 | `eval/decision-probes`、`eval/inspector-slam-panel` |
| `docs` | 文档、README 与开发日志 | `docs/branch-workflow` |
| `chore` | 依赖、`pyproject.toml`、脚本或配置杂项 | `chore/pyproject-deps` |

### 推荐作用域（`<scope>`）

- `core`：领域无关微内核（`loop`、`subloop`、`context`、`budget`）
- `s2`：System Two 推理、Prompt 与适配器
- `s1` / `s1a` / `s1b`：`TacticalController`、`VisualSensor`、`WaypointWalkController`
- `slam`：`SpatialMapMemory`、占据栅格、重定位与语义地标
- `sash`：SASH 四层记忆与 Sawtooth 压缩
- `device`：`scrcpy_client`、`joystick_driver`、录屏与真机驱动
- `profile`：`GameProfile` 及声明式游戏 YAML（如 `profile-last-asylum`）
- `inspector`：`evals/trace_inspector.py`

*跨多模块时可省略 `<scope>`，如 `feat/multi-game-support`。*

---

## 三、标准开发流程

```powershell
# 1. 从 main 拉出工作分支
git checkout main; git pull
git checkout -b feat/s1a-fast-vlm

# 2. 合并到 test 分支做集成 / 实机测试
git checkout test; git pull
git merge --no-ff feat/s1a-fast-vlm
git push origin test

# 3. 验证通过后合入 main 并清理已完成分支
git checkout main; git pull
git merge --no-ff test
git push origin main
git branch -d feat/s1a-fast-vlm
git push origin --delete feat/s1a-fast-vlm
```
