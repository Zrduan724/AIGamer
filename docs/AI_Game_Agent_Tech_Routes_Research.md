# 主流 AI 玩游戏技术路线调研与手游落地方案推荐

> 调研时间：2026-12-03  
> 结合分析样本：`D:\ChromeDownload\4 诊所挂机奖励.mp4`（900×1600 竖屏，30 FPS，35.7 秒）

---

## 一、目前主流的 AI 玩游戏技术路线（6 大路线 × 至少 3 个代表工作）

### 路线 1：深度强化学习与规划搜索（Deep RL / Sample-Efficient & Scalable RL）

核心思路：通过环境交互或大规模离线/自博弈轨迹优化策略与价值函数，结合树搜索或网络正则化追求高操作上限与极低推理延迟。

1. **EfficientZero V2**（清华大学交叉信息研究院 + 上海期智研究院 + 上海人工智能实验室，2024，[arXiv:2403.00564](https://arxiv.org/abs/2403.00564)）
   - 基于 MuZero 的高样本效率通用 RL 框架，将 EfficientZero 扩展到连续控制及多种视觉/状态领域。通过改进采样搜索、价值前缀预测与搜索策略蒸馏，在极少环境交互步数下即可在 Atari 与连续控制任务上达到领先表现。
2. **SimBa / SimbaV2 & V-Simba**（KAIST + Sony AI + UT Austin + Mila，2024–2026，[arXiv:2410.09754](https://arxiv.org/abs/2410.09754) / [arXiv:2502.15280](https://arxiv.org/abs/2502.15280) / [arXiv:2608.07870](https://arxiv.org/abs/2608.07870)）
   - 针对深度 RL 随模型与算力规模扩展时易过拟合与优化不稳定的问题，提出超球面归一化（Hyperspherical Normalization）与分布式价值缩放，抑制非平稳分布下的梯度爆炸和可塑性丧失；后续 V-Simba 将该范式延伸到基于纯视觉像素输入的控制任务，大幅提升视觉 RL 的样本效率与可扩展性。
3. **Hokoff & Mini Honor of Kings**（清华大学 + 腾讯天美工作室群 + 腾讯 AI Lab，2024，[arXiv:2408.10556](https://arxiv.org/abs/2408.10556) / [arXiv:2406.03978](https://arxiv.org/abs/2406.03978)）
   - 面向工业级商业手游《王者荣耀》的离线强化学习与多智能体强化学习体系，提供多层级策略数据集与轻量化可定制环境，展示了复杂商业手游在离线 RL、策略泛化与低算力微调方向的系统化工程方法。

---

### 路线 2：世界模型与想象空间训练（World Models & Neural Game Engines）

核心思路：学习环境动力学模型（潜在空间或视频扩散空间），让智能体在“想象世界”中完成低成本采样、离线规划或直接作为交互式神经环境使用。

1. **Dreamer 4**（Google DeepMind，2025.09，[arXiv:2509.24527](https://arxiv.org/abs/2509.24527)）
   - 基于可扩展 Transformer 与 Shortcut Forcing 目标训练的高精度交互式世界模型，单卡即可实现实时推理。通过少量动作标注视频结合海量无标注视频学习通用环境动力学，在想象空间中完成 RL 策略训练，成为首个纯靠离线数据就在《我的世界》中完成挖钻石（需连续决策超 20,000 步键鼠像素操作）的智能体。
2. **DIAMOND**（日内瓦大学 + 爱丁堡大学 + Microsoft Research，2024，[arXiv:2405.12399](https://arxiv.org/abs/2405.12399)）
   - 将扩散模型引入 RL 世界模型（Diffusion World Model），保留离散隐变量压缩容易丢失的关键小目标视觉细节。在 Atari 100k 基准上创下世界模型类方法的新纪录，并能作为高保真神经模拟器实时运行《CS:GO》等 3D 第一人称射击游戏。
3. **GameNGen / WorldPlay / Matrix-Game 4.0**（Google Research / 腾讯混元 + HKUST / 昆仑万维 SkyworkAI + CUHK，2024–2026，[arXiv:2408.14837](https://arxiv.org/abs/2408.14837) / [arXiv:2512.14614](https://arxiv.org/abs/2512.14614) / [arXiv:2610.27999](https://arxiv.org/abs/2610.27999)）
   - 代表生成式交互世界模型演进主线：GameNGen 首次用扩散模型在单 TPU 上以 20 FPS 实时模拟《DOOM》；WorldPlay 通过双动作表征与长时几何一致性解决交互漂移；Matrix-Game 4.0 将轻量规则引擎（维护持久化世界状态与规则）与实时视频生成解耦，推动世界模型走向可长期游玩的规则一致性环境。

---

### 路线 3：原生端到端视觉-语言-动作游戏基座模型（End-to-End Generalist Gaming VLA / Foundation Action Models）

核心思路：将纯像素画面直接映射到人类原生键鼠或手柄动作，通过大规模跨游戏轨迹预训练与行为克隆/强化学习微调，打造单一通用游戏策略基座。

1. **SIMA 2**（Google DeepMind，2025.12，[arXiv:2512.04797](https://arxiv.org/abs/2512.04797)）
   - 基于 Gemini 基座构建的通用 3D 虚拟世界具身智能体，能够理解高层目标、支持多模态对话与复杂指令拆解，在多款未见过的 3D 商业游戏中展现强跨游戏泛化能力，并可利用 Gemini 自动生成任务与奖励实现开放式自我进化。
2. **NitroGen**（NVIDIA + Stanford + Caltech + UChicago，2026.01，[arXiv:2601.02427](https://arxiv.org/abs/2601.02427)）
   - 开源通用游戏视觉-动作基座模型，利用自动化动作提取管线从公开视频中构建了覆盖 **1,000+ 款游戏、40,000 小时**的互联网级视频-动作数据集。在 3D 动作战斗、2D 高精度平台跳跃和程序生成世界探索中表现强劲，迁移到未见游戏时任务成功率相对从零训练提升最高达 52%。
3. **Game-TARS**（ByteDance Seed，2025.10，[arXiv:2510.23691](https://arxiv.org/abs/2510.23691)）
   - 以人类对齐的原生键鼠输入作为统一动作空间，在超 **500B tokens** 的跨领域轨迹（OS、Web、3D 模拟与 FPS 游戏）上持续预训练。提出衰减连续损失缓解因果混淆，并用 Sparse-Thinking（稀疏思考）平衡推理深度与推理延迟，在开放世界 Minecraft 任务上成功率达到此前 SOTA 的约 2 倍，并在未见 Web 3D 与 FPS 基准上超越多项闭源大模型。
4. **Lumine & Lumine 2**（ByteDance Seed / NTU + NUS，2025.11–2026.12，[arXiv:2511.08892](https://arxiv.org/abs/2511.08892) / [arXiv:2612.02332](https://arxiv.org/abs/2612.02332)）
   - 开源实时 3D 开放世界通用智能体方案。Lumine 以 5 Hz 读取像素并输出 30 Hz 精确键鼠动作，完成数小时复杂主线任务；Lumine 2 扩展至 134 款游戏、10,000+ 小时数据，提出 24 秒短期 + 多分钟情景记忆与 SASH 推理引擎，在单张消费级显卡上实时通关完整现代 3A 游戏。

---

### 路线 4：多模态大模型代理与工具编排（Agentic LLM / VLM Workflow & Compositional Agents）

核心思路：以通用强推理 VLM/LLM 为大脑，配合记忆库、技能库、屏幕定位器、经验检索和反思模块，通过工程化的 Harness/Workflow 驱动游戏，强调零样本/少样本泛化与强长程规划。

1. **Cradle**（北京智源研究院 BAAI + 南洋理工大学 NTU + 中科院软件所，2024，[arXiv:2403.03186](https://arxiv.org/abs/2403.03186)）
   - 提出通用计算机控制（GCC）范式，仅靠屏幕像素和统一键鼠操作驱动。构建了信息收集、自我反思、任务推断、技能管理与行动规划六大模块，成功在《荒野大镖客 2》《星露谷物语》《都市：天际线》等高复杂度商业游戏上完成长达数十分钟的主线任务。
2. **Agent S / Agent S2**（Simular Research，2024–2025，[arXiv:2410.08164](https://arxiv.org/abs/2410.08164) / [arXiv:2504.00906](https://arxiv.org/abs/2504.00906)）
   - 提出“通才-专才组合框架（Compositional Generalist-Specialist Framework）”与经验增强分层规划。将高层任务规划交给强推理模型，将界面精准坐标定位交给专用 Grounding 模型，并引入跨层主动规划与外部知识检索，大幅降低了长程任务中的定位漂移和规划失误。
3. **Orak & PokeAgent Challenge**（KRAFTON + NVIDIA / Princeton + UT Austin，2025–2026，[arXiv:2506.03610](https://arxiv.org/abs/2506.03610) / [arXiv:2603.15563](https://arxiv.org/abs/2603.15563)）
   - 聚焦 LLM/VLM 智能体在多类型商业游戏（动作、策略、卡牌、RPG）及超长上下文、不完全信息博弈（如宝可梦对战与长线 RPG 流程）中的系统评测与模块化微调方案，验证了检索增强记忆、子目标规划与反思组件对长时序游戏决策的决定性作用。

---

### 路线 5：移动端/跨平台原生 GUI 智能体（Native Mobile & Cross-Platform GUI Agents）

核心思路：专为触屏与桌面 UI 交互（点按、长按、滑动、列表滚动、弹窗关闭、红点导航）设计的 VLM 动作模型，通过大规模 GUI Grounding 数据与多轮环境强化学习（Multi-turn RL / RFT）大幅提升 UI 理解与长链路操作成功率。

1. **UI-TARS & UI-TARS-2**（ByteDance Seed，2025.01–2025.09，[arXiv:2501.12326](https://arxiv.org/abs/2501.12326) / [arXiv:2509.02544](https://arxiv.org/abs/2509.02544)）
   - 端到端原生 GUI 智能体标杆。UI-TARS-2 结合大规模数据飞轮、稳定化多轮强化学习（Multi-turn RL）与云端统一沙盒，在 AndroidWorld 达到 73.3、OSWorld 达到 47.5，同时在 15 款游戏测试套件上达到接近人类 60% 的归一化得分，展现出极强的 UI 交互与游戏界面泛化能力。
2. **Mobile-Agent-v3 & GUI-Owl**（阿里巴巴通义实验室 X-PLUG，2025.08，[arXiv:2508.15144](https://arxiv.org/abs/2508.15144)）
   - 开源端到端 GUI 基座模型 GUI-Owl-7B（AndroidWorld 66.4）及其多智能体框架 Mobile-Agent-v3（AndroidWorld 73.3）。提出云端自进化轨迹生产闭环与轨迹感知相对策略优化（TRPO）异步在线 RL，在移动端跨页面导航、容错反思和过程知识利用上高度成熟。
3. **UI-Venus / UI-Venus-2**（蚂蚁集团 Venus Team，2025.08–2026.08，[arXiv:2508.10833](https://arxiv.org/abs/2508.10833) / [arXiv:2609.00028](https://arxiv.org/abs/2609.00028)）
   - 面向真实生产环境的闭环推理-动作 GUI 基座模型。覆盖 170+ 多语言移动应用与桌面系统，结合轨迹级/样本级视觉关键点校验与多模型投票构建高可靠 RL 奖励信号，并内置关键动作安全确认机制，针对真实移动端动态界面做了工程化强化。
4. **AppAgent v2**（腾讯 GY Lab + 西湖大学 + UTS，2024，[arXiv:2408.11824](https://arxiv.org/abs/2408.11824)）
   - 面向灵活移动端交互的轻量代理框架，结合视觉解析与结构化文档探索，通过离线自主探索沉淀 App/游戏页面操作知识库，显著降低在线推理阶段的试错成本。

---

### 路线 6：快慢双系统与分层控制架构（Dual-System / System 1 + System 2 Hierarchical Agents）

核心思路：借鉴认知科学“快思考（System 1）+ 慢思考（System 2）”，将高频实时反应/连续手操控制（轻量视觉策略或小模型）与低频长程规划/记忆反思/异常恢复（大模型）解耦，兼顾实时性与复杂逻辑。

1. **ZETA（Zeroth Embodied Task Agent）**（上海创智学院 + 复旦大学邱锡鹏团队，2026.11，[arXiv:2611.36517](https://arxiv.org/abs/2611.36517)）
   - 采用显式双系统架构，将高频反应式控制（System 1）与长程任务推理/记忆管理（System 2）彻底解耦，并设计双路径推理架构解决历史压缩导致的 KV Cache 不一致问题。成功在《GTA V》中连续完成 20 小时主线任务，并展现出向《GTA VI》的跨游戏零样本迁移能力。
2. **Optimus-3**（哈尔滨工业大学（深圳）+ 鹏城实验室，2025.06，[arXiv:2506.10357](https://arxiv.org/abs/2506.10357)）
   - 在统一框架内融合 System 1 反应执行与 System 2 深度推理，提出双路由对齐 MoE（Task Router 实现任务参数解耦，Layer Router 动态调节推理深度形成 Fast Path / Deep Path），配合双粒度过程-结果协同强化学习（DGRPO），在规划、定位与长程开放任务上全面刷新纪录。
3. **CombatVLA & ROCKET-2**（阿里巴巴淘天集团 / 北京大学 CraftJarvis 团队 + UCLA，2025.03，[arXiv:2503.09527](https://arxiv.org/abs/2503.09527) / [arXiv:2503.02505](https://arxiv.org/abs/2503.02505)）
   - CombatVLA 面向《黑神话：悟空》等高实时 3D 动作游戏，提出行动优先的轻量化视觉-动作推理优化，将动作响应压缩到亚秒级；ROCKET-2 通过跨视角目标分割掩码（Segmentation Mask）将高层语义目标精确锚定到底层高频视觉运动策略（System 1），实现了高层语义规划与底层精确执行的清晰桥接。
4. **Apprentice**（复旦大学 + 浙江大学 + 游族/天游等，2026.11，[arXiv:2611.37849](https://arxiv.org/abs/2611.37849)）
   - 针对纯视觉游戏 Agent 离线模仿数据贵、在线 RL 奖励稀疏的痛点，在训练期引入轻量程序化专家作为示范者与单步评判器（Step-level Judge），结合动作聚焦 SFT 与关键帧自适应在线策略优化，大幅提升纯视觉游戏 Agent 在 9 款游戏 45 个任务中的泛化成功率与实时性。

---

## 二、6 大技术路线优劣势与适用场景汇总对比

| 技术路线 | 核心优势 | 主要劣势 / 瓶颈 | 响应频率 | 数据/算力成本 | 最适合的应用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 深度 RL 与规划搜索** | 策略上限极高（可超人）；推理极快（ms 级）；无大模型 Token 成本 | 高度依赖模拟器/内部状态与稠密奖励设计；换游戏/改版即失效，泛化弱 | 极高（20–60 Hz） | 训练算力高；部署成本极低 | 棋牌、MOBA/RTS 竞技 AI、数值平衡测试、官方拥有源码/加速环境的 AI Bot |
| **2. 世界模型与想象训练** | 可在离线视频/想象空间低成本采样训练；减少真实设备交互磨损 | 复杂 UI 文字/小图标/精确规则易出现幻觉；训练与推理显存开销大 | 中–高（10–20 Hz） | 预训练成本极高 | 真实交互昂贵或不可并行加速的连续控制、离线探索、可玩游戏原型生成 |
| **3. 端到端通用游戏 VLA** | 纯像素到键鼠/手柄统一接口；实时操作流畅；跨同类型 3D/2D 游戏泛化强 | 训练需数千至数万小时带动作标签的视频；对复杂多级菜单/中文长文本 UI 推理弱于通用 VLM | 高（5–30 Hz） | 训练成本极高；推理需中高端 GPU | 3D 开放世界、动作冒险、平台跳跃、FPS 等连续视动控制类游戏 |
| **4. LLM/VLM Agent 编排** | 零样本/少样本快速上线；强语义理解、长程规划、弹窗/异常自恢复能力；易审计调试 | 单步推理慢（1–5 秒/步），难以胜任实时摇杆/躲技能操作；Token 成本随步数线性增长 | 低（0.2–1 Hz） | 训练成本低；在线推理成本中–高 | 回合制、卡牌、SLG 经营策略、多级 UI 菜单流、自动化 QA 探索与任务脚本替代 |
| **5. 原生移动/跨端 GUI Agent** | 对触屏 UI（图标、列表滚动、红点、弹窗、按钮定位）精度极高；开源 7B 模型即强可用 | 擅长离散点击/滑动，难以胜任持续按住虚拟摇杆移动、走位拾取等连续控制动作 | 中低（0.5–2 Hz） | 微调成本低–中；7B 级本地单卡可跑 | 商业手游日常 UI 清红点、领奖励、抽卡、商城/背包管理、跨菜单导航 |
| **6. 快慢双系统（System 1 + System 2）** | **兼具长程逻辑/UI 理解（S2）与高频连续操控（S1）**；成本可控、可模块迭代、工程可控性最强 | 系统架构较复杂，需要设计清晰的 S2→S1 任务规约（Specification）、交接时机与验证/打断机制 | 分层（S1: 5–30 Hz；S2: 0.2–1 Hz） | 中等（可按需混合规则/小模型+大模型） | **混合玩法商业手游（UI 导航 + 摇杆/走位操控 + 随机弹窗）**、长流程 3A/开放世界游戏、生产级自动化测试与代玩 |

---

## 三、示例手游视频深度拆解（`4 诊所挂机奖励.mp4`）

视频是一款典型的**末日生存题材 SLG + 模拟经营混合手游**，完整展示了“从主城进入诊所领取挂机/宝箱/招募奖励并返回主城”的操作流：

### 视频操作时序还原

1. **0–3s（主城视图 → 展开左侧快捷功能列表）**：主城俯视大地图界面，界面周围密布倒计时、活动角标与红点。点击左侧边栏图标展开半透明功能面板（含联盟科技、酒馆招募、诊所、挂机奖励、装备制造）。
2. **3–6s（列表滑动 + 精准点击）**：在快捷列表中向下滑动滚动，定位到「挂机奖励」下的「诊所挂机奖励」条目，点击右侧蓝色箭头按钮跳转。
3. **6–10s（场景切换 + 弹出结算窗）**：进入「诊所」室内俯视场景，自动弹出「离线收入（0小时5分钟，15.8K 铜币）」弹窗；点击黄色「领取」按钮关闭弹窗。
4. **10–19s（实时虚拟摇杆角色走位 + 触碰式收集交互）**：
   - 画面中下方出现**半透明圆形虚拟摇杆（Virtual Joystick）**，玩家**持续按住并动态调整摇杆方向**控制主角在诊所房间内穿行、绕过诊台和人群。
   - 走近带有金色宝箱/图标的 NPC 或诊台旁发光区域触发拾取结算；第 14s 弹出全屏「恭喜获得 200K 铜币（点击屏幕继续）」模态遮罩，点击空白处关闭后继续用摇杆移动到右侧/上方区域。
5. **19–25s（继续摇杆寻路 → 触发批量开箱/招募奖励）**：摇杆控制主角穿过走廊向下走到挂着 `20/20` 招募牌的木板/人群区域，自动触发「恭喜获得」多物品滚动弹窗（幸存者信物、角色碎片等），等待动画结束后点击屏幕关闭。
6. **25–35s（继续移动交互 + 点击右下角「回城」返回主城）**：短暂操控角色收集剩余掉落（蓝色钻石/经验气泡）并触发 NPC 对话气泡，随后点击右下角蓝色「回城」图标返回大地图主城视角。

### 该手游对 AI 的 5 大核心挑战

1. **强混合交互形态（离散 UI 流 + 连续摇杆控角）**：前半段与弹窗处理属于移动端 GUI 离散交互（展开菜单、列表滑动、识字点击、点空白关闭弹窗）；中段（10–25s）属于持续按压拖拽式的虚拟摇杆寻路与触碰交互，需要高频连续闭环反馈。
2. **高密度视觉干扰与红点噪声**：屏幕四周常驻 15+ 个活动入口、红点、聊天滚动条、倒计时与漂浮 `+10` 气泡，纯规则模板容易被遮挡或误触。
3. **强异步弹窗打断**：在摇杆移动过程中，角色碰触宝箱/招募点后会瞬间弹出全屏「恭喜获得」或「离线收入」遮罩，系统必须立刻中断摇杆按压、识别并关闭弹窗，再恢复原有目标。
4. **黑盒安卓画面环境**：依赖外部 ADB/触控与截屏运行，缺乏加速模拟器或直接内存坐标接口。
5. **长尾任务多且版本迭代快**：类似“诊所挂机奖励”的日常模块在 SLG 手游中通常多达数十个（建筑升级、探险、招募、邮件、联盟、活动副本），需要高度可复用的通用框架。

---

## 四、结合手游场景的技术路线推荐

### 总体方案

推荐采用 **「路线 6（快慢双系统架构）为核心骨架 + 路线 5（原生 GUI Agent）负责离散 UI 阶段 + 专用 Navigation Controller（零微调直接接入 Jev / OpenAI Decision API 看路 + Code 20–30 Hz 连续摇杆执行）负责角色移动」** 的混合落地路线。

当前项目仓库 `agent-harness`（`docs/system_one_game_controller.html` 与 `domains/game/controller/`）已具备 `Agent Core (System 2)` + `SubLoopExecutor` + `DecisionModel` + 弹窗恢复 + 离线评测闭环的基础架构。进一步按照交互性质将控制器明确拆分为 **`GUI Controller`（离散界面交互）** 与 **`Navigation Controller`（连续空间运动）**，P0–P1 阶段零微调直接通过 Decision API 跑通闭环与消融基准，再根据评测数据决定是否启动 A800 专项微调。

---

### 1. System 2（慢思考层）：原生 GUI Agent + Harness 任务编排
*参考工作：Mobile-Agent-v3 / UI-TARS-2 / Agent S2 / AppAgent v2*

- **职责范围**：
  - 负责所有**离散 GUI 交互阶段（`GUI Controller`）**：主城找入口、展开左侧菜单、滑动列表定位「诊所挂机奖励」、处理「离线收入」「恭喜获得」等全屏/半屏弹窗、点击「回城」。
  - 负责**任务状态机与异常恢复**：判定当前处于主城、诊所还是结算弹窗；当 `Navigation Controller` 在摇杆走位中被弹窗打断、目标丢失或卡墙超时时接管恢复。
  - 负责向 `Navigation Controller` 下发结构化导航规约（`NavigationSpec`），包含目标描述、视野外粗方向/路标链（Coarse Waypoint Hints）与打断规则，例如：
    ```json
    {
      "controller": "navigation_controller",
      "objective": "控制主角在诊所内移动到金色宝箱 NPC 或下方 20/20 招募牌触发收集",
      "target_priority": ["golden_chest_icon", "recruit_board_20", "floor_diamond_drop"],
      "offscreen_hints": ["若招募牌不在视野内，先沿中间走廊向南穿过门洞进入下方大厅"],
      "action_space": ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "done", "escalate"],
      "interrupt_conditions": [
        "fullscreen_reward_popup_detected",
        "offline_income_modal_detected",
        "target_disappeared_after_approach"
      ],
      "guardrails": {
        "planner_hz": 3,
        "motor_hz": 25,
        "command_ttl_ms": 600,
        "timeout_seconds": 15,
        "on_interrupt": "joystick_stop_and_escalate_to_s2"
      }
    }
    ```
- **模型选型与工程策略**：
  - **UI Grounding + 轻决策**：优先本地部署开源端到端 GUI 模型（如 **GUI-Owl-7B** 或 **UI-TARS-1.5/2 小尺寸版本**），专门处理图标、按钮、红点与中文文字的精准坐标定位，延迟低、无按次 API 费用，中文手游 UI 识别率高。
  - **复杂规划/兜底反思**：仅在首次探索新功能页面、未知弹窗或连续失败重试时，按需路由到更强的通用多模态大模型，将 Token 成本压到最低。
  - **经验沉淀**：将高频固定路径（如“主城 → 左侧栏 → 滑动 → 诊所挂机奖励”）固化为可复用 Skill / 操作图谱，日常执行走低成本快速校验。

---

### 2. System 1（快执行层）：专用 Navigation Controller 架构与三层频率解耦
*参考工作：ROCKET-2 / ZETA / Apprentice / 机器人 Visual Navigation 范式*

针对视频 10–25s 的**浮动虚拟摇杆移动 + 绕过诊台与人群 + 跨房间寻路至 `20/20` 招募牌**场景，将导航能力拆解为 **Motion Control（运动控制）**、**Spatial Navigation（空间导航）** 与 **Obstacle Avoidance（避障与状态估计）** 三个独立模块，采用三层频率解耦：

1. **动作空间重构（浮动摇杆有状态接口 + TTL Watchdog）**：
   - 将角色移动从无状态 `swipe(x1, y1, x2, y2, duration)` 切换为有状态持久接口：`joystick.start()`、`joystick.set_direction(angle, strength, ttl_ms)`、`joystick.stop()`。
   - 底层基于 `scrcpy` Control Protocol 维护同一触控指针生命周期；Runtime 在安全区域自动选定摇杆原点并标定有效半径与死区，模型只需输出运动意图（方向与强度），无需预测摇杆像素坐标。
   - **指令有效期（TTL Watchdog）**：每条移动指令强制携带有效期（如 `600 ms`），推理超时、画面断流或控制器退出时底层自动执行 `joystick.stop()` 刹车，避免失控撞墙。
2. **决策层（System 1 · 零微调优先：直接接入 Jev / OpenAI Decision API）**：
   - **默认免训练上线**：基于 `domains/game/controller/decision_model.py` 现有抽象直接实现 `JevDecisionModel` 与 `VlmDecisionModel`（对接 OpenAI 快速多模态档位，如 `gpt-4o-mini` / `gpt-4.1-mini` / `gpt-5-mini` + Structured Outputs），先做 A/B 对比选优：
     - **Jev Decision API**：专为有限候选动作 + Rubrics 约束设计的低延迟离散视觉决策接口（约 150–400 ms，2–4 Hz），适合作为常规导航主力；
     - **OpenAI 快速多模态 API**：语义与中文文字理解更强，适合复杂陌生场景兜底或在 Jev 接入前快速出 POC（约 700–1800 ms，0.6–1.3 Hz）。
   - **免微调跑稳的 4 个关键工程前提**：
     1. **视觉罗盘降维（Visual Prompting）**：固定动作空间为 8 方向枚举（`move_N` ~ `move_NW`）+ `done / escalate`；送图前在截图上以主角为中心叠加 8 方向编号射线，并将 `blocked_directions` 标红，把空间绕障转化为直观视觉选择题。
     2. **压缩图像与极短输出**：将 `900×1600` 原图缩放为 `360×640` 或 `450×800` JPEG（quality 75）并限制极小 `max_tokens`，把推理延迟压缩一半以上、视觉 Token 费用降低 70%+。
     3. **异步“决策-执行”解耦 + 近距减速**：底层 20–30 Hz Motor Loop 持续平滑推摇杆，上层 Decision Loop 异步更新方向；`ttl_ms` 设为略大于 API 的 P95 延迟（Jev 约 `600–800 ms`，OpenAI 约 `1500–2000 ms`），接近目标时自动下调 `strength` 至 `0.4–0.5` 防止过冲（Overshoot）。
     4. **显式注入视野外先验与运动反馈**：每次请求附带精简结构化状态（`last_direction / movement_detected / blocked_directions / consecutive_stuck_count / offscreen_hint`，约 30–50 tokens），使零微调 API 在单帧调用下即可识别卡墙并持续向门洞/大厅推进。
3. **运动状态估计与毫秒级弹窗急停（`MotionStateEstimator` + `ModalInterruptDetector`）**：
   - 摄像机跟随主角时主角屏幕坐标几乎不变，且诊所内存在大量移动 NPC 与飘字特效，采用**静态背景稀疏特征点匹配（ORB/GFTT + RANSAC 全局平移中位数）**判断真实位移，输出结构化运动状态喂给 Decision API。
   - 底层 20–30 Hz 循环同步运行**毫秒级弹窗急停检测**（监测全屏变暗/遮罩亮度突变或「恭喜获得」横幅），50 ms 内立即 `joystick.stop()` 并返回 `interrupted_by_popup` 交还 System 2，防止把弹出遮罩误判为“撞墙卡住”。
4. **何时触发自研微调（数据驱动的演进闸门）**：
   - 2.5D 斜俯视建筑存在明显透视遮挡与空气墙，跳过工程性价比偏低的纯视觉实时 Occupancy Map；P0–P1 阶段优先依靠 **Jev / OpenAI Decision API + 视觉罗盘 + 运动状态估计** 完成业务闭环。
   - 仅当实测命中以下任一硬瓶颈时，再启动 A800 专项训练轻量单一职责导航策略 $\pi_\theta(a_t \mid o_{t-k:t}, g)$（0.1B–1B，10–20 Hz）：① 拓展至快节奏躲技能/BOSS 战出现延迟过冲；② U 形障碍或窄门洞在叠加视觉罗盘与运动估计后成功率仍低于验收线（如 `< 85%`）；③ 并发云手机规模扩大后公网 API 月成本高于本地 A800 推理成本。

---

### 3. 单一路线的局限性说明

- **纯深度 RL（路线 1）**：缺少游戏内部加速模拟器，真实手机/云手机 1x 实时交互采样效率极低；且每个 UI 活动与弹窗改版均需重设计奖励与重训，投入产出比低。
- **纯世界模型（路线 2）**：商业手游包含大量小字号数值、倒计时、精确按钮和硬性规则，视频生成模型在 UI 文本与精确规则上容易漂移，更适合作为未来数据增强手段。
- **纯通用游戏 VLA（路线 3）**：对 3D 连续操控强，但对 SLG 手游繁杂的中文多级菜单、红点优先级与活动规则理解成本高，且全量数据收集与预训练门槛极高。
- **纯 LLM/GUI Agent（路线 4 / 路线 5）**：在菜单点击与弹窗处理上表现出色，但面对视频中 10–25s 的持续拖拽虚拟摇杆与实时绕桌寻路会出现严重延迟抖动、按压中断和步数膨胀。

---

### 4. 分阶段落地路线图与消融验证矩阵（结合现有 `agent-harness`）

#### 代码模块映射与实施阶段

| 阶段 | 周期 | 对应模块与核心交付 |
| :--- | :--- | :--- |
| **P0** | 1–2 周 | 在 `domains/game/env/android.py` 中基于 `scrcpy` 实现持久触控与 `JoystickDriver`（20–30 Hz 角度插值 + TTL Watchdog 刹车 + 弹窗急停钩子）；将 `gui_controller.py` 接入本地开源 GUI 模型（GUI-Owl-7B / UI-TARS），跑通视频 **0–10s（主城菜单滑动+进诊所+领离线收入）** 与 **25–35s（弹窗关闭+回城）**。 |
| **P1** | 2–4 周 | 新增 `domains/game/perception/motion.py`（背景特征点 RANSAC 运动估计 + 全屏弹窗急停检测）、`JevDecisionModel` 与 `domains/game/controller/nav_controller.py`（实现 `SubLoopExecutor`），**零微调直接接入 Jev / OpenAI Decision API（压缩图 + 8 方向罗盘视觉提示 + 异步 TTL 缓冲）**，做 Jev vs OpenAI A/B 对比并端到端打通「诊所挂机奖励」全 35 秒闭环。 |
| **P2** | 1–2 个月 | 横向扩展至 10–20 个 SLG 日常任务，在 `evals/` 中沉淀回归测试集与 8 项导航量化指标；若消融数据命中延迟、复杂绕障成功率（`< 85%`）或规模化费用闸门，再利用积累轨迹在 A800 上蒸馏训练轻量单一职责导航策略 $\pi_\theta(a_t \mid o_{t-k:t}, g)$。 |

#### 导航消融实验设计与核心验收指标

在统一导航评测集（覆盖**无障碍直线、单障碍物、狭窄门洞、U 形障碍、目标视野外**五类难度）上按步推进消融，精准归因性能瓶颈：

| 实验组 | 新增能力 | 核心验证假设 |
| :--- | :--- | :--- |
| **A（基线）** | 现有 GUI Agent（离散 `swipe`） | 量化当前导航成功率与停顿基线 |
| **B** | `scrcpy` 连续摇杆控制 + TTL + 弹窗急停 | 验证“移动不丝滑/误触弹窗”是否主要由动作接口导致 |
| **C** | 零微调 System 1 Decision API（Jev vs OpenAI + 8 方向视觉罗盘 + 压缩图） | 对比 Jev 与 OpenAI 的延迟、成功率与成本，验证零训练视觉决策上限 |
| **D** | `MotionStateEstimator`（背景 RANSAC 位移 + 受阻方向记忆） | 验证 Agent 能否及时感知撞墙并脱困 |
| **E（按需触发）** | A800 专项轻量导航策略 $\pi_\theta(a_t \mid o_{t-k:t}, g)$ | 仅当 C+D 命中延迟/U 形障碍成功率/并发成本闸门时触发，验证权重训练收益 |

**核心量化验收指标**：`Navigation Success Rate`（成功率）、`Navigation Time`（导航耗时）、`Collision / Stuck Rate`（碰撞卡顿率）、`Unnecessary Stop Rate`（无效停顿率）、`Direction Oscillation`（高频方向摇摆率）、`Overshoot Rate`（过冲率）、`Popup Interrupt Latency`（弹窗急停响应耗时）、`Escalation Rate`（升级交还 System 2 比例）。
