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

接收视觉部分输入的状态空间。由于视觉存在遮挡和不确定性，策略还可以接收状态置信度或历史观测。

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
python play.py --blue runs/demo/best.pt         # 人（红）对神经网络（蓝）
python play.py --red flipper --blue runs/demo/best.pt --speed 4   # 观战，4 倍速
```

`--red` / `--blue` 可以是 `human`、规则基线名（`home`、`l2`、`flipper`、`planner`、`random`）或模型文件路径。`--red-perf` / `--blue-perf` 调整一方 BR 的性能系数（如 `--blue-perf 1.3` 让蓝方移动和动作都快 30%）。人工一方只有在做取放等原子动作时，网络才看得到它的意图。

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
python train.py --hours 12            # PPO 自博弈，结果写到 runs/demo/
python train.py --hours 6 --resume    # 从 runs/demo/latest.pt 接着训练
tensorboard --logdir runs             # 胜率、分差曲线
python evaluate.py runs/demo/best.pt  # 对各规则基线的胜率、比分、建塔位置分布
python evaluate.py runs/demo/best.pt --opp-perf 1.3   # 对手 BR 快 30% 时
pytest                                # 单元测试
```

训练时的对手是当前自己、历史快照和规则基线，其中 `planner` 会按"得分 / 耗时"挑动作并在终局抢封顶和翻转；每局对手 BR 的移动速度和各动作耗时各自在 ±30% 内独立随机。更新所用设备依次选 CUDA、MPS、CPU。

评估时对每个基线按对手性能 x1.0 / x1.3 / x1.6 / x2.0 各打一组。对基线的平均胜率很快到 100%，所以 `best.pt` 按"让分阶梯"选：对 `flipper` 和 `planner`、对手所有参数快 30% / 60% / 100% 时的平均胜率（TensorBoard 里的 `eval/ladder`）。`eval/win_vs_best` 是新模型对当前 `best.pt` 的胜率。

网络是 `Linear → GRU → 策略头 / 价值头`，GRU 的隐状态在一局内延续。观测 163 维，除场上状态外还包括：双方 BR 的实际移动速度与各动作耗时、对手正在执行的高层动作与目标建塔处、自己上一个高层动作及其成败。折扣按比赛时间计算（每秒 0.999），不按决策次数。

模型文件里记录了网络结构和观测版本（`worldsense/obs.py` 的 `OBS_VERSION`）；改了观测的含义或顺序要把版本号加一，旧模型加载时会直接报错而不是悄悄读错输入。

`runs/` 不进 git，模型文件（`runs/demo/best.pt`，约 1.8 MB）需要自行拷贝给组员。

## 仿真的假设

- 规则按 V3 简化：10 座建塔处（每队 2 座专属、2 座 L1 公共、4 座 L2 公共）、塔基/中段/塔顶计分、翻转夺塔、保护法则与五色石（250 分）；不模拟犯规、重试和动作失误。
- TR 不建模，只按固定周期、固定顺序往传递区送地块和天空块。
- BR 有体积、互相挡路；观测是完美真值，包括对手的高层动作（实车上需要由意图预测模块给出）。
- 机器人速度、取放耗时、TR 周期等参数都在 `worldsense/config.py`，可按实车数据修改后重新训练。

## 代码结构

| 文件 | 内容 |
| --- | --- |
| `worldsense/config.py` | 机器人与比赛参数 |
| `worldsense/field.py` | 场地几何、建塔处位置 |
| `worldsense/sim.py` | 比赛仿真（原子动作、计分、保护法则、TR 送料） |
| `worldsense/pilot.py` | 35 个高层动作及其执行器（寻路、避让） |
| `worldsense/baselines.py` | 规则基线策略 |
| `worldsense/obs.py` | World State 向量编码（红蓝镜像共用一个网络） |
| `worldsense/model.py` | 策略 / 价值网络 |
| `worldsense/ui.py`、`play.py` | pygame 对战界面 |
| `train.py`、`evaluate.py` | 训练与批量评估 |
