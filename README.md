# WTR27-WorldSense

本项目是Robocon 2027，BR感知与决策模块，主要思路是：

## 视觉部分

意在构建出一个全局的状态空间，包含全场已知建塔处的堆叠情况、双方位置与速度、对方预测意图、我方持有物品、剩余时间、当前估计得分和保护法则是否已解锁等。

### 全局的状态空间

给决策模型输出的是一个结构化的 World State，例如：

```python
state = {
    "time_remaining": 95,
    "our_robot": {
        "pose": [2.5, 1.8, 1.57],
        "holding": "sky_block"
    },
    "opponent_robot": {
        "pose": [3.2, 2.1, 0.0],
        "holding": "sky_block",
        "predicted_target": "tower_3",
        "estimated_arrival": 4.5
    },
    "tower_3": {
        "level": "L2",
        "base": "red",
        "middle": "blue",
        "top": None
    },
    "protection_unlocked": False
}
```

当然，实际的 World State肯定不止以上这些。

### 对手意图预测

根据最近一段时间的观测，判断对方下一步选择某个目标的概率，预测双方完成动作所需的时间。
可尝试使用Transformer 进行时序意图预测。

# 决策部分

根据得到的状态空间，利用神经网络实时选择最有利于获胜的行动，并输出离散的高维动作。

## 状态空间

策略只读 `WorldState`（`common/worldstate.py`）：本机位姿、手持物概率、云台、当前与上一个高层动作的状态，本方补给，对手位置、手持物、性能与意图分布，每座塔 15 个合法状态的概率与距上次看到的时间，基座和比分估计。

## 动作空间

策略只需要决定做什么、去哪里，输出高纬动作即可。具体的移动、抓取、放置、翻转由可靠的运动控制系统执行。
高维动作例如：

```python
actions = [
    "PLACE_BASE(tower_id)",
    "PLACE_MIDDLE(tower_id)",
    "PLACE_TOP(tower_id)",
    "FLIP_TOP(tower_id)",
    "PICK_FROM_TRANSFER",
    "FETCH_AND_PLACE_STONE",
    "WAIT_OR_REPOSITION"
]
```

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

模型文件记录网络结构和观测版本。`OBS_VERSION < 5` 的旧检查点（读仿真真值的观测、没有注视目标头）加载时报错，需要重新训练。上面的命令使用新的训练目录。`--frontend`（选择检测前端）将在阶段 4 提供，目前感知固定为无噪声代理前端。

训练吞吐量（同一台机器：18 核 Apple Silicon，16 个采样进程，每轮 512 局，PPO 更新在 MPS 上；`python train.py --hours 0.05`）：

| 版本 | 决策 / s | tick / s | 说明 |
| --- | --- | --- | --- |
| 阶段 0（`000c3b1`） | 8317 | 215260 | 只在高层动作结束时决策，网络读仿真真值 |
| 阶段 1（本版本） | 4854 | 67796 | 每 tick 双方都跑代理前端与 WorldModel，决策周期 1.0 s |

两者都从 TensorBoard 事件的墙钟时间算：相邻两轮训练之间的间隔（含采样与 PPO 更新，不含评估）取中位数，决策数为学习方的决策次数，tick 数为每轮 512 局 × 1800 tick。阶段 1 的训练日志另外按采样阶段的墙钟时间打印 `决策/s`、`tick/s`（TensorBoard `perf/*`），约为 6500 决策 / s、92000 tick / s。阶段 1 的 tick 吞吐量约为阶段 0 的 1/3；决策数下降较少，因为有 1.0 s 周期决策，每局学习方的决策次数更多：按整次运行的学习方决策总数 ÷（轮数 × 512 局）计，阶段 0 约 67 次（1131753 ÷ 33 轮），阶段 1 约 129 次（723816 ÷ 11 轮）；自博弈局中双方都计入。

`runs/` 不进 git，模型文件需要自行拷贝给组员。

## 仿真的假设

- 规则按 V3 简化：10 座建塔处（每队 2 座专属、2 座 L1 公共、4 座 L2 公共）、塔基/中段/塔顶计分、翻转夺塔、保护法则与五色石（250 分）；不模拟犯规；动作失败（含放弃、退回）有简化的失败尝试模型。
- TR 不建模，只按固定周期、固定顺序往传递区送地块和天空块。
- BR 有体积、互相挡路。相机装在云台上（参数见 `sense/rig.py`），朝向由策略给出的注视目标决定，视线与高出 L1 0.30 m 的 L2 平台相交时会被挡住。塔位以固定的检测点计算视线。
- 每队每个仿真 tick 由无噪声代理前端按相机视场生成检测帧，`sense/backend/world_model.py` 融合成 WorldState：塔位、基座、对手取最近一次观测，离开视野后保持最后观测值；本方补给按 TR 送料表复现，看到传递区时校正。阶段 1 对手意图恒为均匀分布，性能为标称值、置信度为 0。神经网络的观测与动作掩码都只来自 WorldState；规则基线用仿真真值做决策。
- 机器人速度、取放耗时、TR 周期等参数都在 `common/config.py`，可按实车数据修改后重新训练。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `common/` | 三方共享的静态知识：`config.py` 机器人与比赛参数、`field.py` 场地几何与建塔处、`field_layout.py` 塔位编号与坐标、`rules.py` 计分、保护法则与塔的 15 个状态、`worldstate.py` WorldState 数据结构（`tests/test_boundaries.py` 检查包依赖边界） |
| `sense/` | 感知（只依赖 `common`）：`detections.py` 单帧检测数据结构、`rig.py` 云台相机参数、`backend/world_model.py` 阶段 1 简化后端（检测帧 + 本机信息 → WorldState） |
| `strategy/` | 决策（只依赖 `common` 与 torch）：`actions.py` 高层动作 / 注视目标编号与红蓝镜像、`mask.py` 可行概率与掩码、`obs.py` WorldState 观测编码（红蓝镜像共用一个网络）、`model.py` 双输出头策略 / 价值网络 |
| `simulation/arena/` | 2D 比赛仿真：`sim.py` 比赛仿真（原子动作、计分、保护法则、TR 送料）、`match.py` 对局（每队一个 Seat：代理前端 + WorldModel + Pilot，动作结束 / 前提失效 / 每秒周期三种决策触发）、`pilot.py` 高层动作执行器（寻路、避让、云台）、`baselines.py` 规则基线策略 |
| `simulation/ui.py`、`play.py` | pygame 对战界面 |
| `simulation/scene/`、`simulation/tools/` | 相机视场仿真（3D 场景与交互、扫描工具），见 `simulation/README.md` |
| `train.py`、`evaluate.py` | 训练与批量评估 |
