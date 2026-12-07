# AIGamer 真机实验与优化迭代日志（Optimization Log）

> 测试设备：华为 `TAS-AN00`（`XPL4C19B28007420`，Android 12，`scrcpy v5.0.1` 流 `496×1080 @ 30fps`）  
> 目标游戏：*Last Asylum: Plague*（`com.phs.global`）  
> System One 视觉决策引擎：`jev-1.14.0`（TypeSafe System One 并行 Fan-out：`Choice` + `Noul` + `Box`）  
> 原始完整 Trace 文件保留在本地 `agent-harness/runs/autonomous_s2/*_trace.json`（已被 `.gitignore` 忽略，此处沉淀可追溯的结构化实验结论）。

---

## 一、全链路实验演进总表（Run 0 → Run 6）

| 轮次 | Trace / Commit | System Two 模型 | 本轮核心改动 | 测试任务 | 结果状态 | 总耗时 | S2 均耗时 / 占比 | Prompt Cache 命中率 | GUI 命中 | S1 Nav 过早升级 | 关键实测现象 |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **Run 0** | `75226fe` / `3183f82` | 规则编排 (`GameTaskOrchestrator`) | 打通 `scrcpy v5.0.1` 30fps（`0.8ms` 读帧）+ 25 Hz 不断手摇杆 + Jev `GuiController` & `NavigationController` | 主城→进诊所→收币→回城（固定阶段） | **`completed`** | `10.90s` | `0.51s` (探针) | — | `3/3` | `0` | 零人工干预 10.9s 往返闭环，验证底层硬件与 System One 能力 |
| **Run 1** | `sess_363277f825` (`585267c`) | `gemini-4-neon` | **首次上线 LLM 自主规划 + SASH 四层记忆 + `AnthropicMessagesAdapter`** | 进诊所收铜币，处理弹窗后回城 | `budget_exceeded` | `155.05s` | `12.97s` (`75.3%`) | `7.3%` | `0/1` | `2/4` | 暴露 3 问题：① `allowed_actions=['tap','wait']` 静默过滤导致 GUI 4 步空等；② 摇杆按 RTT 满速盲冲撞墙；③ 开放式收币过于执着 |
| **Run 2** | `sess_8f645f79ef` (`585267c`) | `gemini-4-neon` | Prompt 增加开放式收集收敛原则（收 1–2 堆即推进下一里程碑） | 诊所内收 1–2 堆铜币并立刻回城 | **`completed`** | `86.27s` | `11.22s` (`78.0%`) | `0.0%` | `1/1` | `0/2` | **首次 LLM 全自主跑通**：6 步完成收币（`1.7K→1.9K`）+ 1 步回城，自动沉淀 SQLite Playbook |
| **Run 3** | `sess_2b35d68891` (`4167c47`) | `gemini-4-neon` | **Lumine-2 式有界动作块 + 摇杆 Neutral Hold 刹车 + Jev `step_pace` + GUI 别名校验 + `thinking_budget=192`** | 主城出发→进诊所收 1–2 堆铜币→回城 | **`completed`** | `86.59s` | `9.19s` (`74.3%`) | `5.3%` | **`2/2`** | `2/2` | **从主城完整往返跑通**：进诊所（`1.29s`）与回城（`1.20s`）均 **1 步命中**；收币 `1.9K→2.2K` 消除撞墙盲冲；S2 均耗时降 `29%` |
| **Run 4** | `sess_a2c09c4a10` (`4167c47`) | `gemini-4-neon` | 复杂 3 段复合任务压测基线 | ①进诊所领铜币/抗毒素 ②开急诊宝箱 ③招募栏领幸存者 | `budget_exceeded` | `240.60s` | `10.15s` (`63.3%`) | `1.9%` | `1/1` | `5/12` | 1 步进诊所并扫币 **`2.2K→19.6K`**、抵达招募栏（显示 `0/15`）；暴露：① 视野外搜索低置信度 `escalate` 浪费 `45s`；② 缺少 `0/N` 与无宝箱诚实终止规则；③ 加载屏浪费 1 轮 S2 |
| **Run 5** | `sess_a1c9cd3f1d` (`26801d6`) | `deepseek-v4-flash` | **3 项确定性工程优化**：① Jev 低置信度 `escalate` 门控；② `GuiController` 黑屏加载自动等待；③ `0/N` 诚实终止规则；切换最快可用视觉模型 | 同 Run 4（3 段复合任务） | `budget_exceeded` | `142.06s` | **`3.43s` (`33.8%`)** | **`88.8%`** | `0/0` | **`1/11`** | **S2 提速 3.0×，Cache 命中 `88.8%`，S1 过早升级降 `83%`**；收币 `19.6K→23.4K`；暴露新语义盲区：误把病床治疗气泡当“抗毒素” |
| **Run 6** | `sess_790dd6f779` (`27f91e4`) | `deepseek-v4-flash` | `clinic_topology.yaml` 明确区分“病床治疗气泡 vs 地面可拾取物” | 同 Run 4（3 段复合任务） | `budget_exceeded` | `108.74s` | **`2.81s` (`31.1%`)** | **>90%** | `0/0` | `1/9` (`0/9` 正常 `done`) | 彻底根除病床气泡误判，但暴露“纯文字模糊导航+单帧贪心”导致隔墙硬顶、8/9 次走满 `max_steps` |
| **Run 7** | `sess_7b19cf6eb0` (`6293094`) | `deepseek-v4-flash` | **青色 `[0.1..0.9]` 坐标网格 + `WaypointWalkController` 光流视觉里程计（`mode="walk_to_point"`）+ 门洞两段拆解 + `subloop.step` 细粒度落盘** | 明确化 3 段巡检任务（主走廊收币 + 检查宝箱 + 查招募栏 `0/N` 跳过） | `budget_exceeded` (12步上限) | **`55.10s`** | **`3.15s` (`68.5%`)** | **`97.2%`** | `0/0` | **`0/9` (`7/9` 精准 `done`)** | S1 导航总耗时从 `74.73s` 暴降至 `17.14s`（提速 `4.4×`），连收 4 堆铜币（`24.0K→26.1K`），仅因 12 步默认预算偏小停在收尾前 1 步 |
| **Run 8** | `sess_cc84fd7959` (`ef02f52`) | `deepseek-v4-flash` | **放宽默认任务与 SubLoop 预算**（CLI `max_steps=40 / timeout=360s`、`Budget` `50步 / 600s / 1M tokens`、GUI/Nav/Waypoint 默认步数与超时同步放宽） | 同 Run 7（完整 3 段诊所巡检 + 汇报） | **`completed`** | **`58.12s`** | **`2.72s` (`60.9%`)** | **`92.8%`** | **`1/1`** | **`8/10` 精准到达** | **首次 1 分钟内完整跑通 3 段复杂诊所任务并诚实汇报**：13 步走遍上/中/下厅收币（`26.6K→27.5K`）、确认未刷急诊宝箱、走到左下招募栏核实 `0/15` 跳过、1 步点击「回城」返主城收官 |
| **Run 10** | `sess_c164ddc40b` (`f10e155` · `--profile generic`) | `gemini-3.8-flash` | **`GameProfile` 零先验模式（`generic`）+ `ScrcpyVideoRecorder` 20fps 全程录屏 + `max_tokens=4096` 与空回复重试护栏** | 主城进诊所→收两次病房前铜币→停在左下招募栏→回主城（仅靠自然语言补充说明） | **`completed`** | `153.13s` | `7.83s` (`81.8%`) | `0.0%` | **`2/2`** | `7/10` 精准到达 | 纯零先验泛化全闭环验证：1 步进诊所 → 收币（`27.5K→28.6K`）→ 绕柜台停在招募栏 → 1 步回城 |
| **Run 11** | `sess_c736e26f84` (`6a04177` · `--profile generic`) | `gemini-3.8-flash` | **完整思考/显式决策理由/工具参数 Trace 落盘与轨迹 HTML 展示（`6a04177`）** | 同 Run 10（纯零先验 + 录屏 + 完整推理轨迹） | **`completed`** | **`120.48s`** | `8.81s` (`80.5%`) | `0.0%` | **`2/2`** | **`7/7` (100% 零撞墙)** | **零先验完美闭环**：11 步全程 **0 次撞墙、0 次失败**；1 步进诊所（`1.21s`）→ 连收病房前铜币（`28.6K→41.4K`）→ 丝滑左绕绿叶柜台精准停在左下招募栏（`0/15`）→ 1 步回城（`1.26s`）；10/11 轮记录完整决策理由 |
| **Run 12 (P0)** | `sess_f7c62dab3a` (`9ececf7`) | `gemini-3.8-flash` | **改动一：目标级委派契约（`completion_checks` 多条件）+ 安全探索原语（`close_panel`/`back`）+ 界面突变重判 + `delegate_task` 默认放宽至 40 步/180 秒** | 主线任务链「药园升至2级」：定位药园 → 升级 → 确认 → 领奖 → 保持主城 | **`completed`** | **`42.46s`** | `5.3s` (`约 88%`) | `0.0%` | —（`delegate_task` 链路） | **委派次数从 18 降到 3** | **链式委派生效**：S2 仅 4 轮，其中 1 次委派内部连跑 **9 步 / 12.07s** 完成「定位+升级」，1 次委派 3 步领取奖励；画面确认主线推进至「修建药材仓库 0/1」 |
| **Run 13 (P0 · 10min)** | `sess_0384e51d78` (`6d2dc7c`) | `gemini-3.8-flash` | 无代码改动，10 分钟连续自主游玩压测（`--min-duration 600`、`--max-steps 80`、15fps 录屏） | 自主推进主线至少 10 分钟 | `budget_exceeded`（wall 720s，min-duration 已满足） | **722.33s** | `16.8s/步`（含委派）（`~75%`） | `7.6%` | — | S1：`19 success / 9 escalated / 2 timeout / 1 max_steps`（61%） | 12 分钟推进 **5 个主线阶段**：修建药材仓库 → 药园2级 → 解锁病房 17/17 → 18/19 → 19/19 → 教堂升级至4级；暴露 4 类新瓶颈 |
| **Run 14 (能力上限 10min)** | `sess_f91cd80cb5` (`7d3b761`) | `gemini-3.8-flash` | **放大所有内部计数/风险阈值，仅保留总超时 `--timeout 700` + 新增 `drag` 全向拖屏原语** | 处理战斗/引导/弹窗并推进主线至少 10 分钟 | `budget_exceeded`（wall 700s） | **700.54s** | `6.5s/步`（`33%`） | `17.1%` | — | S1：`12 success / 8 escalated / 1 timeout`（57%），`back_key` 20 次 | 自主打赢黑鼠狂潮 Boss 战 + 推进探索 No.1/No.2 + 重建酒馆 + 派遣 + 免费抽英雄 + **2 次退回相机/桌面后均由 S2 自主重启游戏续玩**；同时暴露 5 个高杠杆卡点（见下节） |
| **Run 15 (修复后 5min+)** | `sess_36067899d2` (`23ea9f3`) | `gemini-3.8-flash` | **动态阶段 `target_box` + `guide_highlight_box` + 单动作无效果熔断 + `back` 置信度/前台包名守卫 + 结构跳变刷新 `start_screen` + Upper Sash 缩至 3** | 持续推进主线至少 5 分钟（`--timeout 400 --min-duration 300`） | **`completed`** | **392.17s** | ~6.4s/轮 | **`20.5%`** | — | S1：`5 success / 6 escalated`（Step 33 单次委派连跑 **45 步 / 56.7s**），`back_key=0`、`scroll_down=0`、`reroute=5` | **0 次退游、0 次主城空刷 `scroll_down`、0 次长时黑夜走墙死循环**；连推探索 No.2–5、英雄杜兰特升级解锁「双风」技能并进入「治疗希莉亚」界面 |
| **Run 16 (代码驱动 S1 + `tap_ui` 5min+)** | `sess_82f1547029` (`3881bc4`) | `gemini-3.8-flash` | **单步 UI 升格为 `tap_ui`（自带加载自等与场景同步）+ `TacticalController` 彻底收敛为 4 个确定性代码技能循环 + `JevVisualSensor` 窄算子 + 2-Strike + 双重到达门禁** | 治疗希莉亚 + 推进主线建造/升级/诊所/战斗/探索至少 5 分钟（`--timeout 360 --min-duration 300`） | `budget_exceeded`（wall 360s，min-duration 300s 已满足） | **363.02s** | ~7.4s/轮 | `19.0%` | **`tap_ui` 20/20** | **S1：`7/7 success (100% 成功率，0 次 escalate)`** | **S1 与 `tap_ui` 零失误**：完成解毒剂治疗希莉亚、探索 No.5 & No.6、开扩土地、诊所接诊急诊英雄 **艾希（Ashe）** 往返取药治愈全链条（45/100 → 100/100 → 解锁 SSR 艾希） |
| **Run 17 (10min 长程压测)** | `sess_367f301c6d` (`68adea4`) | `gemini-3.8-flash` | 无代码改动，10 分钟长程压测（`--timeout 660 --min-duration 600`，15fps 录屏 `run17_10min.mp4`） | 持续推进主线至少 10 分钟 | `budget_exceeded`（wall 660s，min-duration 600s 已满足） | **660.87s** | ~6.4s/轮 | `5.2%` | **`tap_ui` 66/66** | S1：`2 success / 1 timeout / 4 escalated` | **前 8 分钟推进极快（`tap_ui` 66 次全中）**：招募海伦娜 → 建探索者营地并派遣 → 连续打通 **探索 No.7、No.8、No.9、No.10（含 Boss 战手控放艾希+杜兰特技能）** → 建城墙并连升 **Lv.2 → Lv.3** → 进诊所推「护士2升至2级」；最后 2 分钟卡在「护士2升级地垫」并暴露 4 个明确问题（见第七节） |
| **Run 18 (护士地垫专项验证)** | `sess_cc9bdfde92` (`8342d47`) | `gemini-3.8-flash` | **分离初始折线撞障计数与 S1 2-Strike 计数 + `wait_and_collect` 弹窗后放宽判据 + `completion_criteria` 设为可选 + `last_asylum.yaml` 补齐 `exploration_map`、`combat_battle` 与镜头回弹规则** | 专项复测 Run 17 卡死 147s 的「护士2升至2级 (1/2)」任务 | **`completed`** | **67.20s** | `5.38s/轮` | `0.0%` | **`tap_ui` 2/2** | **S1：`2/2 success (0 次 escalate)`** | **一次彻底通关此前卡死 147s 的场景**：Step 2 点任务条镜头平移后，Step 3 不传盲点 `waypoints`，先向北走过走廊（`253.8px`），Step 4 顺通道踩上护士地垫停留完成升级（`cond_prob=0.93`），Step 5 领奖推进至「病房6升至2级 (1/2)」 |
| **Run 19 (`deepseek-v4-flash` 10min)** | `sess_6d2517946a` (`9fed584` + 默认切换) | `deepseek-v4-flash` | 切换 S2 默认模型为 `deepseek-v4-flash`，10 分钟长程实测（`--timeout 660 --min-duration 600`，`run19_deepseek_10min.mp4`） | 持续推进「病房6升至2级」及后续主线至少 10 分钟 | `budget_exceeded`（wall 660s，min-duration 600s 已满足） | **664.40s** | **`4.65s/轮`**（`47.6%`） | **`57.0%`**（峰值 93%） | `tap_ui` + `atomic_tap` 44 次 | S1：`8 success / 4 escalated`（67%） | **前 4 分钟极快完成病房6升级、SSR 艾希升级与「穿戴装备 (1/1)」**；后 7 分钟卡在「解锁药膳厅 (0/1)」，录屏抓到关键根因：**`tap_ui` 传 `settle_seconds=2.5..3.0s` 错过 1.2s 短暂镜头平移画面** |
| **Run 20 (SASH 重构专项验证)** | `sess_617182449b` (`a029f53`) | `deepseek-v4-flash` | **SASH 根因重构**：WorkingState 置尾保缓存 + 真实 Sawtooth 分段切片 + 16×16 感知停滞检测 + Upper Sash 扩至 6 且多样性淘汰 + `TransientWindowSampler` 区间峰值帧采样 | 专项复测 Run 19 卡住 7 分钟的「解锁药膳厅 (0/1)」 | `budget_exceeded`（wall 180s） | **186.94s** | `6.8s/轮` | **65.3%**（`cached=107,264`） | `tap_ui` 2/2 | S1：`4 success / 2 escalated` | **SASH 三项核心能力全部命中**：① **Step 2 & Step 13 精准抓拍瞬态镜头峰值帧**；② **前缀缓存飙升**；③ 6 槽 Upper Sash 零重复覆盖；同时暴露 `not loc.visible` 早退 Bug（仅走 2 步 `cond_prob=0.08` 即误判 `done`） |
| **Run 21 (早退修复 + 里程碑语义回填复测)** | `sess_7cbf25fdd0` (`d53c18a`) | `deepseek-v4-flash` | **增加 `ever_saw_target_near` 门禁禁止未见目标早退 + `s2_observation` 自动回填里程碑语义 + `subloop` 保留真实原因 + 修正 `cache_hit_ratio` 口径** | 复测「解锁药膳厅 (0/1)」（起点在诊所南围栏外树林） | `budget_exceeded`（wall 180s） | **196.34s** | `~6.0s/轮` | **`66.7%`**（`cached=138,624`） | `tap_ui` 8/8 | S1：`0 success / 1 escalated` | **验证三项修复全生效**：① 实测 `cache_hit_ratio=66.7%`；② 每个里程碑均自动回填了高质量 `s2_observation` 中文/英文语义描述；③ 未再触发 `not loc.visible` 假完成早退；同时抓到场景分类 Bug（诊所南门误判为 `exploration_map`） |
| **Run 22 (场景分类 + HUD 过滤复测)** | `sess_16dc1e5da1` (`63e47f8`) | `deepseek-v4-flash` | **按优先级排序场景分类（`clinic_indoor=18 > exploration_map=12`）+ 任务条左右分区提示 + `walk_to_target` 屏蔽边缘 HUD 框** | 复测「解锁药膳厅 (0/1)」（起点在诊所南围栏外树林） | `budget_exceeded`（wall 200s） | **202.60s** | `~6.5s/轮` | **`63.1%`**（`cached=73,472`） | `tap_ui` 5/5 | S1：`0 success / 2 escalated` | **Run 21 问题全部清零**：全程 `clinic_indoor`（0.93–0.96）**0 次误分类**、0 次撞向 HUD 任务条、Step 3 S1 连走 20 步从围栏外直接跨过拱门走进主廊；同时抓到最后一个误报：`click_to_move_suspected` 在已走 `>1000px` 后卡角时误触发（诱使 S2 花 60s 点地板），已在 `d53c18a` 后续补丁中限定仅 `subactions==0 且 net_px<25` 才触发 |

---

## 四、Run 14 能力上限压测暴露的 5 个关键卡点与根因

1. **`back_key` 无条件可连按 19 次，导致两次直接退出游戏回到手机桌面 / 锁屏相机**（S2 Step 15、Step 31）：
   - 根因：S1 在主城/剧情对话/战斗结束后拿不到目标 Box 时，`JevTacticalPolicy` 低置信度选了 `back`（`c=0.32–0.54`），连续发送 `adb keyevent 4` 直接触发系统退回桌面；同时当前没有任何“仍在目标游戏包名内”的前台保护。
2. **`scroll_down` 代替不了“点不到目标”，在主城大地图上空刷 40 次浪费 71.9 秒**（S2 Step 2）：
   - 根因：`tactical_policy.py` 的 `jev_tap_missing_box->proactive_scroll_down` 在没有检查“当前是否有可滚动列表”或“画面是否真发生变化”的情况下，对无滚动条的主城大地图连续空刷 40 次 `scroll_down`，直到撞上放宽后的 `max_consecutive_stalls=40` 才停。
3. **黑夜/户外探索场景下 `WaypointWalkController` 连续 40 次走 0–2px 浪费 94.8 秒**（S2 Step 13）：
   - 根因：黑暗手电探索地图（暗绿草地 + 稀疏光点）缺乏高对比角点纹理，且该模式实际支持直接点击目标格子互动（S2 在 Step 14 用一次 `atomic_tap` 即破局）；S1 在全方向受阻 40 次之间反复换向硬试，而未早些切换 `tap_target` 或升级。
4. **放宽 `max_consecutive_stalls=40` 的双刃剑效应**：
   - 正面效果：消除了“4 步就中断”的碎片感，S1 一口气跑通了 25 步黑鼠战前准备、20 步酒馆建造；
   - 负面效果：当确实选错了动作类型（无列表大地图空刷 `scroll`、低纹理探索区走不动）时，40 次重试把本来 3 秒的错误放大成了 70–95 秒的集中浪费——说明**任务总步数上限应该大，但“同一动作连续 N 次画面 MAD < 5 无变化”的局部早停与动作屏蔽必须保留**。
5. **`drag` 原语本轮未被 Jev 触发一次（0/261 步）**：
   - 原因：当目标不可见且 `tap_target` 缺框时，`tactical_policy.py` 第 5 步拦截规则硬写了 `proactive_scroll_down`，抢在 `drag` 之前把所有 `tap_missing_box` 全部拐去了垂直 `scroll_down`。

---

## 五、Run 15 验证结论与新暴露的 2 个精确代码 Bug

- **已验证生效的改进**：
  - `back_key` 从 20 次降为 **0 次**（Step 19 的低置信度 `back` 被 `back_guarded` 拦截，全程未再退出游戏）；
  - 主城空刷 `scroll_down` 从 57 次降为 **0 次**；`drag` 已能在需要时被触发（2 次）；
  - Step 33 单次委派内部连跑 **45 步 / 56.7s** 完成战斗 + 过场 + 领奖。
- **新发现的 2 个精确 Bug**：
  1. **`disabled=['tap']` 动作名不匹配**：`tactical_controller.py` 写入 `record_action_outcome("tap", ...)`，但 `tactical_policy.py` 的 `allowed_actions()` 使用的动作名是 **`"tap_target"`**，导致 Step 13 和 Step 34 虽然记入了 `disabled=['tap']` 却并未真正禁用 `tap_target`。
  2. **`target_box` 低置信度穿落与 `guide_highlight_box` 为空**：在 Step 2、6、13 出现 `out.action == "tap_target"` 且 `target_visible_prob > 0.85`，但 `target_box.confidence` 为 `0.18–0.21`（低于 `0.28`），且 `guide_highlight_box` 返回 `None`，直接穿落到 `policy_escalate(act=tap_target)` 提前交还。

---

## 六、Run 16 观察记录（暂缓调整的边界现象）

- **现象**：`walk_to_target` 在 `Step 19`（14 步 / `38.0s`、`dist_px=184.9`）与 `Step 21`（22 步 / `47.1s`、`dist_px=64.7`）贴近病患推车/白色触发地垫边缘时，角色实际已经触发游戏内治疗进度条（界面上方出现 `0/100` 读条），但因为 `target_box` 中心距主角中心尚未落入 `42px`（@496px 宽）硬阈值半径内，控制器仍继续做多轮视觉伺服微调，随后通过 `dual_gate_arrived` 正常收敛返回 `success`。
- **处理策略**：**暂不修改参数**，先记录观察；若后续同类触发圈/推车交互反复出现“已贴边触发读条但仍微调 10+ 步”的情况，再考虑放宽近圈判定阈值（例如在 `70px` 内且连续 2 步出现交互反馈时直接触发驻留与验收）。

---

## 七、Run 17（10 分钟长程实测）推进成果与新暴露的 4 个问题

- **推进成果（前 513 秒，共 82 轮 S2，`tap_ui` 66/66 命中）**：
  - 完成海伦娜招募、回主城领取阶段奖励、建造「探索者营地」并派遣海伦娜入驻；
  - 连续攻克 **探索 No.7、No.8、No.9、No.10（含 Boss 战手控触发艾希与杜兰特大招 + 开宝箱）**；
  - 新建「城墙」并连续升级至 **Lv.2 → Lv.3**（完成 `3/3` 主线奖励领取）；
  - 进入诊所室内，完成「护士2升至2级 (1/2)」，推进至 `1/2` 的第二个护士升级节点。
- **新暴露的 4 个清晰问题**：
  1. **诊所镜头平移（Panning）破坏了 `WaypointWalkController` 的位置参考系（Steps 70–82，卡住 147s）**：
     - 点左下角主线任务「护士2升至2级」后，游戏把**镜头平移到了远处的 `护士 400/200` 升级地垫（地垫居中 `(0.50, 0.50)`，而角色当时并不在屏幕里，在下方或隔着房间）**；随后一旦推一下摇杆，镜头会瞬间拉回主角所在区域，升级地垫立刻从视野消失，而 S2 还在不断重复“点任务条看远方 → 用新镜头里的 `(0.50, 0.50)` 盲走 → 镜头弹回撞墙”的死循环。
  2. **S2 下发 `waypoints` 在障碍物上触发 `2-Strike` 秒退（Steps 71/74/76/79）**：
     - Step 71–79 四次 `walk_to_target` 全是 **2 步（5–9 秒）就因 `two_strike_obstacle_limit` 退出**：`#01` 走 S2 手画的 `initial_polyline` 直接撞墙记 Strike #1，`#02` S1 找方向再撞记 Strike #2 直接升级，未能沿灰色主走廊完成长距离跨区寻路。
  3. **`run_autonomous_agent.py` 存在 `timeout=60s` 传参或默认值截断风险 + `Step 28` 战斗等待超 60s 失败**：
     - Step 27 `gemini-3.8-flash` 显式传了 `"timeout_seconds": 60`，随后 Step 28 `wait_and_collect` 连等 30 步（其中 #08 成功点掉胜利弹窗，但未认出已回主城，`cond_prob` 停在 `0.35–0.49`）正好卡到 `61.89s > 60.0s` 触发 `Budget exceeded` 失败；另外注意 `run_tactical` 工具虽然代码默认值已放大，但大模型自己有时仍会在 JSON 里手填 `timeout_seconds: 60`。
  4. **所有步的 `scene` 在 Step 5–69 一直停留在 `modal_popup` + 缓存命中率仅 `5.2%`**：
     - 当游戏进入新场景（探索地图 / 战斗布阵 / 建造确认草图 / 城墙升级面板）时，`last_asylum.yaml` 只定义了 `town_overworld / clinic_indoor / modal_popup` 三个场景，探索图和战斗界面被 Jev 归类为 `modal_popup`（`cache_hit_ratio` 也因此只有 `5.2%`）。

---

## 八、Run 19（`deepseek-v4-flash` 10 分钟实测）结果与问题记录

- **模型对比结论**：
  - 速度与缓存：`deepseek-v4-flash` 单轮均耗时 **`4.65s`**、Prompt Cache 命中率 **`57.0%`**（稳定阶段达 **93%**），明显快于 `gemini-3.8-flash`（`6.4–7.8s/轮`、缓存 `5–20%`）。
  - 规划稳定性：`deepseek-v4-flash` 在已知任务上推进利落（前 4 分钟连推病房 6 升级、SSR 艾希升级与穿戴装备），但在卡壳时更容易产生“试探性幻觉动作”（如 Step 23 为测 UI 响应点背包、Step 49 称点右侧并不存在的箭头、重复多次 `observe_screen`）。
- **后 7 分钟卡在「解锁药膳厅 (0/1)」的 3 个根因**：
  1. **`tap_ui` 的 `settle_seconds=2.5..3.0s` 错过了短暂镜头平移（关键发现）**：逐 0.5 秒抽查 `run19_deepseek_10min.mp4`（`run19_pan_check.jpg`）证实，点击左下任务条后游戏确实将镜头短暂平移到了诊所上区走廊的 **`药膳厅 500/500` 地垫**，但该平移仅停留 **~1.2 秒** 便弹回；而模型在 Step 36/44/51/56 全部给 `tap_ui` 传了 `settle_seconds=2.5~3.0s`，导致截屏永远在镜头弹回后才拍，S2 从未见过 `药膳厅` 的真实方位。
  2. **缺少“点击后 0.6s 抓拍峰值帧”机制**：对会触发短暂镜头指引的任务条，若仅取 `settle` 结束后的最后一帧，很容易错过瞬时引导信息。
  3. **横向建造栏 vs 纵向 `scroll_and_tap`**：Step 37–39 回主城打开底部建造栏时，`scroll_and_tap` 固定垂直滑动导致立刻报 `scroll_not_scrollable_stopped_fast`（随后 S2 自主切 `atomic_swipe` 横划排查，确认主城建造栏无药膳厅）。

---

## 二、阶段性核心量化收益总结

1. **底层视觉取帧提速 `1,800×`**：`adb screencap`（`1483 ms`）→ `scrcpy v5.0.1` 内存解码流（`0.81 ms` BGR / `10.8 ms` JPEG）。
2. **System Two 决策提速 `4.6×`**：`gemini-4-neon` 初始均耗时 `12.97s/步` → `deepseek-v4-flash` + SASH 前缀缓存 **`2.81–3.15s/步`**（Prompt Cache 命中率最高达 **`97.2%`**）。
3. **System One `GuiController` 一次命中率拉满**：修复动作枚举别名后，主城教堂气泡进诊所（`1.19–1.29s`）与诊所回城（`1.20s`）稳定 **1 步直达**。
4. **System One 走位从“盲人摸象”跃升为“指哪走哪”**：引入青色坐标网格 + `WaypointWalkController` 视觉里程计后，单次走位耗时从 `7–11s` 暴降至 **`0.63–1.58s`**，正常精准到达率从 **`0/9`（Run 6）跃升至 `7/9`（Run 7）**，S1 总耗时下降 **`77%`**（`74.73s → 17.14s`），总任务 12 步时间减半（`108.74s → 55.10s`）。

---

## 三、当前剩余瓶颈与下一轮重点

1. **`deepseek-v4-flash` 串行调用 `update_plan` 浪费步数**：在 Run 6 中，Step 2 和 Step 7 仅调用 `update_plan` 未同时下发 `run_navigation_controller`，平白消耗 2 个 S2 步数；可在 Prompt 中强约束“每次调用 `update_plan` 时应在同一轮并行调用下一个行动工具”。
2. **长距离跨区探索（诊所上厅 ↔ 下厅）耗时占比已转移到 System One（`68.9%`）**：
   - 原因：目前单次 `run_navigation_controller` 的有界动作块在开阔走廊里仍偏保守（`cruise` 仅 480ms），跨整个诊所上下大厅往往需要 2–3 次 `NavigationController` 调用；
   - 解法：引入轻量**主城左侧快捷面板直达**（直接读出 `招募栏` 与 `急诊宝箱` 数量并一键跳转），以及在 `clinic_indoor` 开阔主走廊上放宽 `cruise` 单块时长与步数上限。
3. **关于 `gemini-3.8-flash` 备忘**：当前 `.env` 网关（`aibase.ai37.net`）对该 Key 返回 `403 model not allowed`，白名单内可用的多模态+工具调用模型实测基准如下：
   - `deepseek-v4-flash`：`2.32s`（最快，已作为高频测试主力）
   - `claude-haiku-4-5-20251001`：`5.69s`
   - `gemini-4-neon`：`8.44s`
   - `claude-sonnet-5`：`12.28s`
