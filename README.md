# WTR27-WorldSense

面向 Robocon 2027「女娲补天」的建筑机器人（BR）感知与决策项目。你可以在 2D 场地上手动对战、旁观规则策略，或用 PPO 自博弈训练机器人，让它同时学习**下一步做什么、云台看哪里**。

当前决策版本为 **v7**。训练使用无噪声代理前端，按视场、距离和遮挡生成检测结果。实拍图像检测、定位滤波和实车表现仍待验证。

[快速开始](#快速开始) · [对战](#对战) · [训练与评估](#训练与评估) · [相机仿真](#相机仿真) · [开发指南](#开发指南) · [v7 验证结果](#v7-验证结果)

[视觉接口](docs/sense-interface.md) · [决策原理](docs/decision-v7.md) · [比赛规则 V3](规则V3.md)

## 快速开始

**首次运行无需模型权重。** 以下命令均在仓库根目录执行。已有 Python 3.12 环境可跳过创建步骤，直接激活自己的环境。

### 安装

```bash
conda create -n WTR-27 python=3.12
conda activate WTR-27
python -m pip install -r environment.txt
```

如需用 NVIDIA 显卡训练，先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装与 [environment.txt](environment.txt) 版本匹配的 CUDA 版 PyTorch。使用 CPU 或 Apple Silicon 可直接继续。

```bash
python play.py --red planner --blue l2 --speed 4
```

对战窗口会以 4 倍速播放红方 `planner` 和蓝方 `l2` 的比赛。按 **P** 暂停，**回车** 重开，**Esc** 退出。

在没有图形界面的机器上，安装依赖后可直接运行下面的命令。终端会列出 `planner` 对五种规则策略的战绩，每种对手各打两局。

```bash
python evaluate.py planner --games 2 --seed 42
```

## 对战

直接运行 `python play.py` 即可控制红方，对手默认为蓝方 `l2`。右侧面板显示当前可用操作、双方比分、保护法则、五色石状态和 AI 的动作。

| 按键           | 操作                                                       |
| -------------- | ---------------------------------------------------------- |
| W / A / S / D  | 移动                                                       |
| E              | 与最近的可用目标交互，取放地块、放天空块、接收或安放五色石 |
| R              | 拿天空块                                                   |
| F              | 翻转对方塔顶                                               |
| 空格           | 上下 L2 平台                                               |
| P / 回车 / Esc | 暂停 / 重开 / 退出                                         |

### 切换对手与倍速

`--red` 和 `--blue` 都可以指定人工操作（`human`）、规则策略（`home`、`l2`、`flipper`、`planner`、`random`）或 v7 模型的 `.pt` 文件路径。

```bash
# 控制红方，挑战更快的蓝方
python play.py --blue flipper --blue-perf 1.3

# 已有 v7 权重时，旁观规则策略与神经网络对战
python play.py --red planner --blue runs/strategy-v7/best.pt --speed 4
```

`--speed` 调整整场比赛的播放速度。`--red-perf` 和 `--blue-perf` 改变单方机器人的性能，例如 `--blue-perf 1.3` 将蓝方移动速度乘以 1.3，取放等动作的耗时除以 1.3。

### 查看神经网络的判断

每个由神经网络控制的队伍都有一个独立的感知窗口。主场地会标出该队的相机视场和估计的对手位置。关闭感知窗口后，对战继续。

从上到下可以看到相机画面和检测框、十座塔的状态概率、对手意图与比分估计，以及最近一次决策时的预测和动作。例如，`PLACE_BLOCK(4)` 表示向 4 号塔放地块，`SITE(4)` 表示云台看向该塔。

人工和规则策略都没有独立的感知窗口。规则策略直接读取仿真真值。要观察神经网络如何根据有限视野决策，可以先[训练一个可加载的模型](#用-cpu-试跑一轮)。

## 训练与评估

仓库不附带权重，`runs/` 也不纳入 Git。组员间需单独传递 v7 权重，v6 及更早的检查点无法加载或续训。**新实验请使用空目录**，以免覆盖已有结果。

### 用 CPU 试跑一轮

用一个进程打两局，完成一次参数更新，再加载刚保存的模型进行评估或观战。

```bash
python train.py --device cpu --workers 1 --games 2 --iterations 1 --run runs/quick
python evaluate.py runs/quick/latest.pt --games 2 --seed 42
python play.py --red planner --blue runs/quick/latest.pt
```

[训练程序](train.py)默认每 10 轮评估一次，因此第 1 轮结束时只有 `latest.pt` 可用。这次试跑用来验证训练和加载流程，胜负没有参考价值。

### 正式训练与续训

```bash
# 新实验，训练 12 小时
python train.py --hours 12 --run runs/strategy-v7

# 从同一目录的 latest.pt 继续，再训练 6 小时
python train.py --hours 6 --run runs/strategy-v7 --resume
```

| 参数                               | 含义                                                                      |
| ---------------------------------- | ------------------------------------------------------------------------- |
| `--workers`、`--games`         | 采样进程数和每个进程每轮的对局数。两者相乘为每轮总局数                    |
| `--hours`、`--iterations`      | 本次运行的时长和轮数上限。默认时长 1 小时，达到任一上限后完成当前轮并保存 |
| `--eval-every`、`--eval-games` | 评估间隔和每种对手在各性能档位的目标局数，默认分别为 10 轮和 50 局        |
| `--device`                       | 默认依次尝试 CUDA、MPS、CPU。指定不可用的设备会报错                       |
| `--bf16`                         | 在支持 BF16 的 CUDA 设备上启用混合精度                                    |

仿真、感知和采样推理都在 CPU 上运行。主进程使用所选设备更新 PPO 参数。

<details>
<summary>检查 CUDA 支持，复现 GPU 短训与 BF16 续训</summary>

```bash
python -c "import torch; print(torch.__version__, 'CUDA', torch.cuda.is_available(), 'BF16', torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
```

先训练 6 轮并评估，再从第 6 轮续训 2 轮。若显卡不支持 BF16，去掉第二条命令的 `--bf16`。CUDA 使用融合 Adam，混合精度模式下 GRU、概率和损失仍使用 FP32。

```bash
python train.py --device cuda --workers 4 --games 4 --iterations 6 --eval-every 6 --eval-games 2 --run runs/cuda-check
python train.py --device cuda --bf16 --workers 4 --games 4 --iterations 2 --resume --run runs/cuda-check
```

</details>

### 选择检查点与查看曲线

| 训练目录中的文件          | 生成时机与用途                                                                                        |
| ------------------------- | ----------------------------------------------------------------------------------------------------- |
| `latest.pt`             | 每次评估后和训练正常结束时保存。含网络、优化器、对手池与随机数状态，供续训使用                        |
| `best.pt`               | 首次评估后生成，之后仅在[选模排名](docs/decision-v7.md#如何选择最佳模型)提高时更新。用于对战和独立评估 |
| `eval.csv`              | 每次评估追加各对手、各性能档位的胜率和分差                                                            |
| `events.out.tfevents.*` | TensorBoard 记录的损失、预测指标、评估结果和采样吞吐量                                                |

在另一个终端激活同一环境，回到仓库根目录，运行 `tensorboard --logdir runs` 查看曲线。

### 独立评估

用相同的随机种子分别测试同速和加速对手。[评估脚本](evaluate.py)中的 `--games 100` 表示对**每种**规则策略打 100 局，每条命令共 500 局。选用偶数局能让红蓝双方的出场次数相同。

```bash
python evaluate.py runs/strategy-v7/best.pt --games 100 --seed 42
python evaluate.py runs/strategy-v7/best.pt --games 100 --seed 42 --opp-perf 1.3
```

输出包括胜、待裁判、负的局数，双方均分、五色石安放率、全塔分布和翻转次数。若要排查两车长时间互相卡位，可单独运行以下命令。

```bash
python -m simulation.tools.jam_stats --red planner --blue runs/strategy-v7/best.pt
```

## 相机仿真

**检查相机安装高度、俯仰角和整塔入镜距离**时，使用独立的 3D 视场工具。参数、快捷键与遮挡限制见[相机仿真器说明](simulation/README.md)和[详细操作手册](simulation/README_仿真工具使用说明.md)。

```bash
# 交互式调整相机和塔的状态
python -m simulation.tools.sim_app

# 无界面出图，单相机距塔 800 mm
python -m simulation.tools.sim_app --shot out.png --cameras 1 --dist 800

# 将覆盖率数据和曲线写入 runs/coverage/，保留仓库中的示例文件
python -m simulation.tools.coverage_sweep --out runs/coverage
```

**对战和训练**使用[代理前端](simulation/frontends/surrogate.py)。它根据水平视场（69.54°）、8 m 距离上限和 L2 平台遮挡判断可见性。感知窗口的检测框来自已知几何投影，近处的塔即使被判为可见，也可能超出渲染画面，面板会标注「画面外」。

## 开发指南

每队独立维护一份局面估计。`WorldModel` 汇总检测帧、本机位姿和动作反馈，生成 `WorldState`。神经网络根据这份快照选择动作和注视目标，再由执行器负责导航、避让和取放。

| 要修改的部分                       | 代码入口                                                                                                                                                                            | 允许依赖（标准库之外）     |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| [`common/`](common/) 场地与规则   | [配置](common/config.py) · [塔位坐标](common/field_layout.py) · [规则](common/rules.py) · [检测接口](common/detections.py) · [WorldState](common/worldstate.py)                      | NumPy                      |
| [`sense/`](sense/) 视觉与定位     | [相机参数](sense/rig.py) · [定位](sense/localizer.py) · [视觉接口文档](docs/sense-interface.md)                                                                                      | `common`、NumPy          |
| [`strategy/`](strategy/) 决策     | [WorldModel](strategy/world_model.py) · [观测](strategy/obs.py) · [动作掩码](strategy/mask.py) · [策略网络](strategy/model.py)                                                       | `common`、NumPy、PyTorch |
| [`simulation/`](simulation/) 仿真 | [仿真](simulation/arena/sim.py) · [对局循环](simulation/arena/match.py) · [执行器](simulation/arena/pilot.py) · [规则策略](simulation/arena/baselines.py) · [界面](simulation/ui.py) | 可使用上述各包             |

[依赖检查](tests/test_boundaries.py)同时约束策略层只能通过 `WorldState` 读取局面。提交改动前可运行完整测试，或按改动范围单独验证。

```bash
python -m pytest -q
python -m pytest tests/test_boundaries.py tests/strategy -q
python -m pytest tests/simulation/test_scene_tools.py tests/simulation/test_surrogate.py tests/simulation/test_pilot.py -q
```

## v7 验证结果

决策 v7 使用 919 维观测，默认网络有 775,773 个参数，输出 38 个高层动作和 17 个注视目标。已有短训验证了 CUDA 训练、BF16 续训和评估流程。**40 局短测中，每个对手和性能档位组合仅有 2 局**，还不足以判断策略胜率、预测准确率或实车表现。

- [决策 v7 详解](docs/decision-v7.md)介绍局面估计、动作切换、云台控制、训练与选模。
- [测试与性能记录](docs/decision-v7.md#验证记录)列出测试环境、吞吐量、历史对照和待验证事项。
- [比赛规则 V3](规则V3.md)和[系统设计](docs/superpowers/specs/2026-12-08-worldstate-vision-design.md)说明仿真假设与设计依据。
