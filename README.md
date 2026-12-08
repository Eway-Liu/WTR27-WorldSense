# WTR27-WorldSense

Robocon 2027 BR 的感知与决策模块。核心思路是把"看"和"想"分开：

- **视觉（sense）** 负责"看"：从相机图像得到单帧检测结果（看到了哪些塔、什么颜色、运动物体在哪、传递区里有几个块），并融合里程计估计本机位姿。
- **决策（strategy）** 负责"想"：先由 `WorldModel` 把检测序列和本机信息整理成对局面的判断 `WorldState`（各建塔处的堆叠状态、本方补给、本机与对手的位置和手持物、对手意图、比分估计等），再由神经网络根据 `WorldState` 实时选择高层动作和云台注视目标。决策部分不读仿真真值，也不做视线判断。
- **仿真（simulation）** 目前代替真实相机和赛场。将来把仿真图像换成实拍图像，视觉和决策代码不改就能上车。

完整设计见 [docs/superpowers/specs/2026-12-08-worldstate-vision-design.md](docs/superpowers/specs/2026-12-08-worldstate-vision-design.md)，阶段 0–1 的实施计划见 [docs/superpowers/plans/2026-12-08-worldstate-phase0-1.md](docs/superpowers/plans/2026-12-08-worldstate-phase0-1.md)。负责视觉部分的同学请看 [视觉部分接口文档](docs/sense-interface.md)。

# 设计

## 架构：双前端，视觉与决策分开

```
           ┌─ 代理前端 SurrogateFrontend（仿真真值 + 相机几何 + 噪声）─┐
仿真 Sim ──┤                                                        ├─► FrameDetections ─┐
           └─ 渲染 ─► 图像 ─► 图像前端 ImageFrontend ────────────────┘     （每帧）       │
真实相机 ────────────► 图像 ─► 图像前端 ImageFrontend ─────────────────►                │
                                                                                      ▼
里程计 ──────────────────────────────► 本机定位 Localizer ─► 位姿估计 ─┐        （以上为 sense）
                                                                     ▼
本机自身信息 SelfInfo（比赛时刻、本机动作日志、性能）──────────► WorldModel           （以下为 strategy）
                                                                     │
                                                                     ▼
                                                  WorldState ─► 观测 / 掩码 / 网络与执行器
```

- **代理前端**不出图，按相机视场和遮挡直接生成检测结果，用于几万局自博弈训练。
- **图像前端**跑真正的检测算法（仿真渲染图或实拍图），用于视觉模型训练、综合评估和对战。它的实测误差用来校准代理前端的噪声。
- **本机定位 `Localizer`**（`sense/localizer.py`）融合定位观测与里程计，给出本机位姿估计。图像前端把画面里的东西换算到场地坐标要用这个位姿，所以定位留在视觉部分。
- **`WorldModel`**（`strategy/world_model.py`）融合带时间戳的检测帧、位姿估计和本机信息，形成对局面的判断 `WorldState`。策略网络、动作掩码和执行器只读 `WorldState`。
- 视觉与决策之间只通过 `common/detections.py` 里的类型交接。每队一套前端 + 定位 + WorldModel，彼此独立；本机定位和 `WorldModel` 都是上车代码。

## 约束

- BR 与 TR 之间禁止通信（规则 11.11）。本方传递区库存、五色石是否送到、本机手持物都靠视觉识别，TR 的固定送料表作为先验。
- 相机内外参准确已知，本机在场地上的位姿需要估计。
- 对手外观事先未知，手持物可能被结构遮住，所以对手状态主要靠时序和事件推断（例如"塔长高了、不是我放的 → 对手放了一块"）。

## 包与依赖边界

| 包 | 职责 | 只能依赖 |
| --- | --- | --- |
| `common` | 场地几何、规则与计分、参数、视觉与决策之间的检测类型、`WorldState` 数据结构 | 标准库、numpy |
| `sense` | 相机参数、本机定位、检测器（图像前端，由视觉部分负责） | `common`、numpy |
| `strategy` | `WorldModel`、高层动作与注视目标、可行概率与掩码、观测编码、策略网络 | `common`、numpy、torch |
| `simulation` | 比赛仿真、前端、执行器、对局循环、界面、相机仿真工具 | 全部 |

`tests/test_boundaries.py` 解析 import 语句守住这张表，并检查 strategy 内部的策略部分（动作、掩码、观测、网络）只读 `WorldState`，不直接读检测帧。

## 决策时机、前提失效与云台

策略随时重新判断，而不是做完一个动作才想下一个。满足任一条件就重新决策：

1. 当前高层动作结束（成功或失败）；
2. 当前高层动作的**前提失效**；
3. 距上次决策满 1.0 s（`Config.decision_period`）。

周期决策选出同一个动作时，执行器继续执行，不重新规划、不重置计时。

- **可行概率 `p(m)`**：在当前 `WorldState` 的信念下，动作 `m` 的全部前提（本机手持物、目标对象状态）同时成立的概率。
- **掩码**：只放行 `p(m) ≥ 0.1` 的动作。正在执行的动作只要 `p(m) ≥ 0.05` 就仍可继续选。
- **前提失效**：正在执行的动作 `p(m) < 0.05` 时立即中断并重新决策，状态记为 aborted。两个阈值形成滞回，避免在阈值附近反复中断又选回。不区分原因：看到了新画面，或长时间没看到而信念下降，都会触发。

例：15 秒前看到 4 号塔只有一个红色塔基，策略去拿块准备放中段；取完块转头看到 4 号塔已被对手放满，`PLACE_BLOCK(4)` 的可行概率降到 0，策略根据"手里有块、人在 4 号塔旁"重新决定去哪。

**动作**：38 个高层动作，其中三个用来处理"手里的东西不再有用"：

- `DISCARD_BLOCK`：就地丢弃一个地块。按规则 5.1.3 作废并远程暂停 BR（默认 10 s）。
- `RETURN_BLOCK` / `RETURN_TOP`：把地块或天空块放回本方传递区，之后可以重新拿取。
- 天空块不能就地丢弃（规则 6.2.2：故意使塔顶无效会被取消资格），五色石不能丢弃或还料。

**云台**：单相机装在云台上（±π），策略的第二个输出头选择注视目标，共 17 个：自动、10 座建塔处、中央基座、本方 / 对方传递区、对手、本机载物位、扫视。执行器在两次决策之间持续对准所选目标。

## WorldState

决策层唯一的输入（`common/worldstate.py`）：

- 剩余时间、比分估计；
- 本机：位姿与协方差、平台、手持物概率、云台转角、注视目标、当前与上一个高层动作及其状态（running / ok / failed / aborted）；
- 本方补给：传递区库存、保护法则是否解锁、五色石状态；
- 对手：是否可见、上次看到的时间、位置与速度、平台、手持物、性能估计及置信度、意图分布；
- 每座塔 15 个合法状态（塔块序列 × 塔顶）的概率与上次看到的时间；
- 中央基座状态。

# 进度

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 0 | 仓库重组为 `common` / `sense` / `strategy` / `simulation`，行为不变 | ✅ 完成 |
| 1 | 数据结构；云台；丢弃 / 还料动作；注视目标输出头；三种决策触发；决策层只读 `WorldState`，删除旧 `Perception`；无噪声代理前端；简化版后端（直接采用最新观测）；`OBS_VERSION = 5` | ✅ 完成（独立车头航向推迟到阶段 2） |
| 2 | `WorldModel` 完整版：塔位信念（随对手可达性增长的不确定性）、本方补给、对手跟踪、事件推断、规则意图基线；阶段 1 遗留各项 | 待开始 |
| 3 | 代理前端噪声（手设参数，含定位与里程计噪声）、相机几何查找表；决策在噪声下的鲁棒性；重新训练；吞吐量下降不超过 2 倍 | 待开始 |
| 4 | 学习型意图模型（GRU / Transformer）；对局录制 | 待开始 |

目前的重点是**仿真与决策**，即 `FrameDetections` 和 `Localizer` 位姿估计之后的部分。视觉部分（检测器、图像前端、定位滤波）由负责视觉的同学按 [视觉部分接口文档](docs/sense-interface.md) 独立推进，两条线通过 `common/detections.py` 解耦。与视觉部分的对接（渲染桥接、`--frontend image`、换上定位滤波、用图像前端校准代理噪声）随视觉进度安排，不排入上表，详见设计文档第 12 节。

阶段 1 的现状：

- 189 个测试全部通过。
- 训练吞吐量约为阶段 0 的 1/3（tick / s），每局决策次数约为阶段 0 的 2 倍，详见下文"训练与评估"。
- 定位和 `WorldModel` 还是简化版：定位观测直接采用；塔位、基座、对手取最近一次观测，离开视野后保持最后观测值；对手意图恒为均匀分布，对手性能为标称值。

阶段 1 遗留、并入阶段 2 的事项（详见设计文档第 12 节）：

- 车头航向独立于行进方向，并有自己的转向速度；
- 主动切换动作目前记为 aborted，需要新增 switched 状态；
- 旧 `Perception` 的对手性能估计、意图线索、已目击送达数下界尚未迁移；
- `return_time` 未按性能系数缩放；
- 若干缺失的测试（丢弃 / 还料对手持与补给的影响、周期决策下的动作超时等）；
- 阶段 3 之前压缩每 tick 的 `WorldModel` 开销，并在吞吐量基准中把决策周期开销与前端开销分开。

# Demo：仿真对战与神经网络决策

用一个简化的 2D 比赛仿真验证"结构化 World State → 神经网络高层决策"的思路：网络只输出高层动作（去哪座塔放什么、翻谁的塔顶、取放五色石），移动与取放由执行器完成。组员可以用键盘操作一台 BR 与网络对抗。

## 安装

```bash
conda create -n WTR-27 python=3.12
conda activate WTR-27
pip install -r environment.txt
```

有 NVIDIA 显卡的机器先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装 CUDA 版 torch，再执行最后一步。

## 对战

```bash
python play.py                                  # 人（红）对规则基线 l2（蓝）
python play.py --blue runs/worldstate/best.pt   # 人（红）对神经网络（蓝）
python play.py --red flipper --blue runs/worldstate/best.pt --speed 4    # 观战，4 倍速
```

`--red` / `--blue` 可以是 `human`、规则基线名（`home`、`l2`、`flipper`、`planner`、`random`）或模型文件路径。`--red-perf` / `--blue-perf` 调整一方 BR 的性能系数（如 `--blue-perf 1.3` 让蓝方移动和动作都快 30%）。

| 按键 | 作用 |
| --- | --- |
| W A S D | 移动 |
| E | 交互：拿地块 / 放地块 / 放天空块 / 接、放五色石（取最近的目标） |
| R | 拿天空块 |
| F | 翻转对方塔顶 |
| 空格 | 上 / 下 L2 |
| P / 回车 / Esc | 暂停 / 重开 / 退出 |

右侧面板会显示当前可用的操作、双方得分、保护法则与五色石状态，以及 AI 当前的意图（高层动作名与云台注视目标名，如 `PLACE_BLOCK(4)  注视 SITE(4)`）。

## 训练与评估

```bash
python train.py --hours 12 --run runs/worldstate   # PPO 自博弈
python train.py --hours 6 --run runs/worldstate --resume
tensorboard --logdir runs                         # 胜率、分差、吞吐量曲线
python evaluate.py runs/worldstate/best.pt         # 胜率、比分、建塔位置分布
python evaluate.py runs/worldstate/best.pt --opp-perf 1.3
pytest
```

训练时的对手是当前自己、历史快照和规则基线，其中 `planner` 会按"得分 / 耗时"挑动作并在终局抢封顶和翻转；每局对手 BR 的移动速度和各动作耗时各自在 ±30% 内独立随机。更新所用设备依次选 CUDA、MPS、CPU。

评估时对每个基线按对手性能 x1.0 / x1.3 / x1.6 / x2.0 各打一组。对基线的平均胜率很快到 100%，所以 `best.pt` 按"让分阶梯"选：对 `flipper` 和 `planner`、对手所有参数快 30% / 60% / 100% 时的平均胜率（TensorBoard 里的 `eval/ladder`）。`eval/win_vs_best` 是新模型对当前 `best.pt` 的胜率。

网络是 `Linear → GRU → 高层动作头 / 注视目标头 / 价值头`，GRU 的隐状态在一局内延续。决策层只读 `WorldState`，观测编码见 `strategy/obs.py`（`OBS_VERSION = 5`，335 维）：剩余时间；本机位置、朝向、平台、手持物概率、性能、云台相对车头转角的 sin/cos、当前注视目标，当前与上一个高层动作（类别 + 目标建塔处、running / ok / failed / aborted 状态、距开始的时间）；本方补给；对手（是否可见、距上次看到的时间、位置、速度、平台、手持物、性能及置信度、意图分布）；每座塔 15 个状态的概率（颜色换成"本方 / 对方"）与距上次看到的时间；基座；比分估计。全部按"本方在西半场"镜像，红蓝共用一个网络。

- 动作：高层动作 38 个（含丢弃地块、还地块、还天空块），由 `strategy/mask.py` 按 `WorldState` 计算可行概率，不低于 0.1 才可选；注视目标 17 个（AUTO、10 座建塔处、基座、本方 / 对方传递区、对手、自身载物位、扫描），不加掩码。PPO 的比率与熵都取两个头之和。
- 决策时机：当前高层动作结束、前提失效（可行概率低于 0.05，先中断再决策，状态记为 aborted）或距上次决策满 1.0 s（`Config.decision_period`）时重新决策；原子动作执行中不打断。规则基线读仿真真值，只在动作结束或真值前提失效时决策。
- 奖励使用仿真计分，折扣按比赛时间计算（每秒 0.999）。

模型文件记录网络结构和观测版本。`OBS_VERSION < 5` 的旧检查点（读仿真真值的观测、没有注视目标头）加载时报错，需要重新训练。上面的命令使用新的训练目录。`--frontend`（选择检测前端）在与视觉部分对接时提供，目前感知固定为无噪声代理前端。

训练吞吐量（同一台机器：18 核 Apple Silicon，16 个采样进程，每轮 512 局，PPO 更新在 MPS 上；`python train.py --hours 0.05`）：

| 版本 | 决策 / s | tick / s | 说明 |
| --- | --- | --- | --- |
| 阶段 0（`000c3b1`） | 8317 | 215260 | 只在高层动作结束时决策，网络读仿真真值 |
| 阶段 1（本版本） | 4854 | 67796 | 每 tick 双方都跑代理前端与 WorldModel，决策周期 1.0 s |

两者都从 TensorBoard 事件的墙钟时间算：相邻两轮训练之间的间隔（含采样与 PPO 更新，不含评估）取中位数，决策数为学习方的决策次数，tick 数为每轮 512 局 × 1800 tick。阶段 1 的训练日志另外按采样阶段的墙钟时间打印 `决策/s`、`tick/s`（TensorBoard `perf/*`），约为 6500 决策 / s、92000 tick / s。阶段 1 的 tick 吞吐量约为阶段 0 的 1/3；决策数下降较少，因为有 1.0 s 周期决策，每局学习方的决策次数更多：按整次运行的学习方决策总数 ÷（轮数 × 512 局）计，阶段 0 约 67 次（1131753 ÷ 33 轮），阶段 1 约 129 次（723816 ÷ 11 轮）；自博弈局中双方都计入。

`runs/` 不进 git，模型文件需要自行拷贝给组员。

## 测试相机仿真

项目里有两套相机仿真。以下命令都在 `WTR-27` 环境里运行。

### 3D 相机视场工具（`simulation/scene`、`simulation/tools`）

用来判断给定安装高度和俯仰角时，某个距离上能不能看全塔。

```bash
pytest tests/simulation/test_scene_tools.py -v                    # 场地几何、遮挡、第一人称渲染、界面交互
python -m simulation.tools.sim_app                                # 交互界面，右侧实时显示相机画面
python -m simulation.tools.sim_app --shot out.png --cameras 1 --dist 800   # 无头出图：距塔 0.8 m
python -m simulation.tools.sim_app --towers "all=,3=RB/r,7=R"     # 先清空，再指定 3 号、7 号塔的状态
python -m simulation.tools.coverage_sweep                         # 逐距离统计可见比例，输出 coverage.csv / coverage.png
```

交互界面的操作：

- 左键拖动相机或视锥平移；`W A S D` 移动，方向键转向和俯仰，左 `Shift` / `Tab` 降低 / 升高。
- `1` / `2` / `3` 把相机放到距最近的塔 0.5 / 1.0 / 2.0 m 处。
- 右下角面板逐个切换每座塔的塔基、中段、塔顶；`P` 把相机画面存到 `simulation/captures/`。

参数和已知限制见 [simulation/README.md](simulation/README.md)。

### 对战仿真里的云台相机（代理前端）

训练时实际使用的相机。它不渲染图像，而是按云台朝向、水平视场（69.54°，由实测内参算出）、8 m 距离和 L2 平台遮挡，直接算出这一帧看到了哪些塔位、基座、传递区和对手。

```bash
pytest tests/simulation/test_surrogate.py tests/simulation/test_pilot.py -v   # 可见性、遮挡、各注视目标的云台瞄准
pytest tests/strategy/test_obs.py -k mirrored -v                             # 红蓝镜像对局下双方看到的内容一致
python play.py --red l2 --blue l2 --speed 2                                  # 观战，右侧面板显示 AI 的动作与注视目标
```

对战界面目前不画相机视野，也不标出这一帧看到了哪些塔。

## 仿真的假设

- 规则按 V3 简化：10 座建塔处（每队 2 座专属、2 座 L1 公共、4 座 L2 公共）、塔基/中段/塔顶计分、翻转夺塔、保护法则与五色石（250 分）；不模拟犯规；动作失败（含放弃、退回）有简化的失败尝试模型。
- TR 不建模，只按固定周期、固定顺序往传递区送地块和天空块。
- BR 有体积、互相挡路。相机装在云台上（参数见 `sense/rig.py`），朝向由策略给出的注视目标决定，视线与高出 L1 0.30 m 的 L2 平台相交时会被挡住。塔位以固定的检测点计算视线。
- 每队每个仿真 tick 由无噪声代理前端按相机视场生成检测帧，`sense/localizer.py` 给出本机位姿，`strategy/world_model.py` 融合成 WorldState：塔位、基座、对手取最近一次观测，离开视野后保持最后观测值；本方补给按 TR 送料表复现，看到传递区时校正。阶段 1 对手意图恒为均匀分布，性能为标称值、置信度为 0。神经网络的观测与动作掩码都只来自 WorldState；规则基线用仿真真值做决策。
- 机器人速度、取放耗时、TR 周期等参数都在 `common/config.py`，可按实车数据修改后重新训练。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `common/` | 三方共享的静态知识：`config.py` 机器人与比赛参数、`field.py` 场地几何与建塔处、`field_layout.py` 塔位编号与坐标、`rules.py` 计分、保护法则与塔的 15 个状态、`detections.py` 单帧检测与本机信息（视觉 → 决策的接口）、`worldstate.py` WorldState 数据结构（`tests/test_boundaries.py` 检查包依赖边界） |
| `sense/` | 视觉（只依赖 `common`）：`rig.py` 云台相机参数、`localizer.py` 本机定位（定位观测 + 里程计 → 位姿估计） |
| `strategy/` | 决策（只依赖 `common` 与 torch）：`world_model.py` 阶段 1 简化版 WorldModel（检测帧 + 位姿估计 + 本机信息 → WorldState）、`actions.py` 高层动作 / 注视目标编号与红蓝镜像、`mask.py` 可行概率与掩码、`obs.py` WorldState 观测编码（红蓝镜像共用一个网络）、`model.py` 双输出头策略 / 价值网络 |
| `simulation/arena/` | 2D 比赛仿真：`sim.py` 比赛仿真（原子动作、计分、保护法则、TR 送料）、`match.py` 对局（每队一个 Seat：代理前端 + 本机定位 + WorldModel + Pilot，动作结束 / 前提失效 / 每秒周期三种决策触发）、`pilot.py` 高层动作执行器（寻路、避让、云台）、`baselines.py` 规则基线策略 |
| `simulation/ui.py`、`play.py` | pygame 对战界面 |
| `simulation/scene/`、`simulation/tools/` | 相机视场仿真（3D 场景与交互、扫描工具），见 `simulation/README.md` |
| `train.py`、`evaluate.py` | 训练与批量评估 |
