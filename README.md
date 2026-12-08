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

策略接收带置信度的部分观测，包括塔位的最后可见状态、对手位置与意图、对手性能和比分估计。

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
python play.py --blue runs/partial-obs/best.pt  # 人（红）对神经网络（蓝）
python play.py --red flipper --blue runs/partial-obs/best.pt --speed 4   # 观战，4 倍速
```

`--red` / `--blue` 可以是 `human`、规则基线名（`home`、`l2`、`flipper`、`planner`、`random`）或模型文件路径。`--red-perf` / `--blue-perf` 调整一方 BR 的性能系数（如 `--blue-perf 1.3` 让蓝方移动和动作都快 30%）。相机能看到对手正在取放或翻塔时，网络会收到相应的意图线索。

| 按键 | 作用 |
| --- | --- |
| W A S D | 移动 |
| E | 交互：拿地块 / 放地块 / 放天空块 / 接、放五色石（取最近的目标） |
| R | 拿天空块 |
| F | 翻转对方塔顶 |
| 空格 | 上 / 下 L2 |
| P / 回车 / Esc | 暂停 / 重开 / 退出 |

右侧面板会显示当前可用的操作、双方得分、保护法则与五色石状态，以及 AI 当前的意图。

## 训练与评估

```bash
python train.py --hours 12 --run runs/partial-obs   # PPO 自博弈
python train.py --hours 6 --run runs/partial-obs --resume
tensorboard --logdir runs                          # 胜率、分差曲线
python evaluate.py runs/partial-obs/best.pt         # 胜率、比分、建塔位置分布
python evaluate.py runs/partial-obs/best.pt --opp-perf 1.3
pytest
```

训练时的对手是当前自己、历史快照和规则基线，其中 `planner` 会按"得分 / 耗时"挑动作并在终局抢封顶和翻转；每局对手 BR 的移动速度和各动作耗时各自在 ±30% 内独立随机。更新所用设备依次选 CUDA、MPS、CPU。

评估时对每个基线按对手性能 x1.0 / x1.3 / x1.6 / x2.0 各打一组。对基线的平均胜率很快到 100%，所以 `best.pt` 按"让分阶梯"选：对 `flipper` 和 `planner`、对手所有参数快 30% / 60% / 100% 时的平均胜率（TensorBoard 里的 `eval/ladder`）。`eval/win_vs_best` 是新模型对当前 `best.pt` 的胜率。

网络是 `Linear → GRU → 策略头 / 价值头`，GRU 的隐状态在一局内延续。观测为 178 维，包含本方状态、对场上目标和对手的部分观测、估计分差，以及本方上一个高层动作和执行结果。奖励使用仿真计分，折扣按比赛时间计算（每秒 0.999）。

模型文件记录网络结构和观测版本。当前 `OBS_VERSION = 4`（场地坐标统一为毫米、+X 正北、+Y 正西，塔位编号见 `common/field_layout.py`），此前的检查点需要重新训练。上面的命令使用独立的训练目录。

`runs/` 不进 git，模型文件需要自行拷贝给组员。

## 仿真的假设

- 规则按 V3 简化：10 座建塔处（每队 2 座专属、2 座 L1 公共、4 座 L2 公共）、塔基/中段/塔顶计分、翻转夺塔、保护法则与五色石（250 分）；不模拟犯规、重试和动作失误。
- TR 不建模，只按固定周期、固定顺序往传递区送地块和天空块。
- BR 有体积、互相挡路。相机覆盖最近一次实际移动方向前方 180°，停车时保留朝向，开局朝向场地内侧。默认相机高出所在平台 0.25 m，视线与高出 L1 0.30 m 的 L2 平台相交时会被挡住。塔位以固定的检测点计算视线。
- 每队每个仿真 tick 独立更新视野。塔位离开视野后保留最后可见值，置信度默认每 15 秒减半，从未看到的塔位置信度为 0。神经网络的动作掩码也使用这份塔位记忆。规则基线用仿真状态做决策。
- 对手位置只在可见时提供。意图由可见的取放或翻转动作近似推断。性能以配置标称值起步，依据连续目击的位移和完整动作耗时更新，每项参数有独立置信度。对手估计分来自记忆中的塔和基座状态，以及目击到的搬运数量下界，按各部分的分值覆盖估算置信度。
- 机器人速度、取放耗时、TR 周期等参数都在 `common/config.py`，可按实车数据修改后重新训练。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `common/` | 三方共享的静态知识：`config.py` 机器人与比赛参数、`field.py` 场地几何与建塔处、`field_layout.py` 塔位编号与坐标、`rules.py` 计分与保护法则 |
| `sense/` | 视觉包（图像到场上状态），目前为空，尚未实现 |
| `strategy/` | 决策：`actions.py` 高层动作编号与红蓝镜像、`obs.py` 部分观测向量编码（红蓝镜像共用一个网络）、`model.py` 策略 / 价值网络 |
| `simulation/arena/` | 2D 比赛仿真：`sim.py` 比赛仿真（原子动作、计分、保护法则、TR 送料）、`match.py` 对局（每队一个 Seat：代理前端 + WorldModel + Pilot，动作结束 / 前提失效 / 每秒周期三种决策触发）、`pilot.py` 高层动作执行器（寻路、避让、云台）、`baselines.py` 规则基线策略 |
| `simulation/ui.py`、`play.py` | pygame 对战界面 |
| `simulation/scene/`、`simulation/tools/` | 相机视场仿真（3D 场景与交互、扫描工具），见 `simulation/README.md` |
| `train.py`、`evaluate.py` | 训练与批量评估 |
