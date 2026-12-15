# WTR27-WorldSense

面向 Robocon 2027「女娲补天」的建筑机器人（BR）感知与决策项目。你可以在 2D 场地上手动对战、旁观规则策略，或用 PPO 自博弈训练机器人，让它同时学习**下一步做什么、云台看哪里**。

当前决策版本为 **v7**。训练使用无噪声代理前端，按视场、距离和遮挡生成检测结果。实拍图像检测、定位滤波和实车表现仍待验证。

[快速开始](#快速开始) · [对战](#对战) · [训练与评估](#训练与评估) · [相机仿真](#相机仿真) · [开发指南](#开发指南) · [v7 验证结果](#v7-验证结果)

[视觉接口](docs/sense-interface.md) · [决策原理](docs/decision-v7.md) · [比赛规则 V3](规则V3.md) · [未来的更新预告](未来的更新预告.md)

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

`--red` 和 `--blue` 都可以指定人工操作（`human`）、原有规则策略（`home`、`l2`、`flipper`、`planner`、`random`）、[两阶段基线](#两阶段基线)或 v7 模型的 `.pt` 文件路径。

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

### 两阶段基线

基线名按 `两位塔号-开局方式-后续战术` 组合。下面的红方按顺序建 0、5 号塔，蓝方采用 0、2 号塔的镜像路线，允许提前翻塔。

```bash
python play.py --red 05-strict-builder --blue 02-opportunistic-adaptive --speed 4
```

[抢石阶段](simulation/arena/openings.py)按红方塔号指定，蓝方自动镜像。默认池包含 `05`、`15`、`07`、`02` 的 `strict` 和 `opportunistic` 两种方式，以及 `20` 的 `opportunistic` 方式。严格模式依次争夺目标塔，灵活模式已有一座全塔时可提前翻转其他公共塔顶。解锁后利用运输时间补地块、清空载物位并接石。还可以手动指定池外合法顺序，例如 `50-strict-planner`。

**任一方安放五色石后**，基线在下一次决策时使用[后续战术](simulation/arena/tactics.py)。9 种开局与下列 7 种战术共组成 63 种默认组合，训练只用其中 12 种，见[对手池](docs/decision-v7.md#回报与对手池)。

| 战术 | 决策规则 |
| --- | --- |
| `planner` | 沿用原有的单位时间收益估值 |
| `builder` | 优先补地块，积累不会因翻顶而转移的分数 |
| `flipper` | 优先选择预计每秒能改变最多分差的翻转 |
| `denier` | 比较双方持物和完成时间，抢先操作对手有机会完成的公共塔 |
| `endgame` | 平时使用 Planner，最后 30 秒考虑对手能否翻回，择机完成最后一次翻转 |
| `lookahead` | 搜索最多三步取料、建塔和翻转，按预计净分和耗时选动作 |
| `adaptive` | 根据实时分差选择抢建、干扰、规划或追分，最后 30 秒进入终局战术 |

## 训练与评估

仓库不附带权重，`runs/` 也不纳入 Git。组员间需单独传递 v7 权重，v6 及更早的检查点无法加载或续训。**新实验请使用空目录**，以免覆盖已有结果。选模标准改动前的检查点不能在原目录续训，需把 `latest.pt` 单独复制到新目录，再用 `--run 新目录 --resume` 接着训练。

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
| `--eval-every`、`--eval-games` | 评估间隔和每种对手在各性能档位的目标局数，默认分别为 10 轮和 50 局。每 5 次评估有 1 次加打不参与选模的对手 |
| `--device`                       | 默认依次尝试 CUDA、MPS、CPU。指定不可用的设备会报错                       |
| `--bf16`                         | 在支持 BF16 的 CUDA 设备上启用混合精度                                    |

仿真、感知和采样推理都在 CPU 上运行。主进程使用所选设备更新 PPO 参数，每轮只需约 1 秒，因此训练时 GPU 大部分时间空闲是正常的。

Windows 会把后台进程（如经 SSH 启动的训练）限制在能效核上。训练和评估脚本启动时会自动[解除限制](simulation/process.py)。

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
| `eval.csv`              | 选模总分及其组成、留出基线胜率，以及原有五种对手和两种两阶段强基线在各档位的胜率与分差 |
| `eval_stages.csv`       | 每次评估按对手和性能档位追加分阶段指标，包括已有的最佳模型，完整评估时还有轮换的两阶段对手 |
| `events.out.tfevents.*` | TensorBoard 记录的损失、预测指标、评估结果和采样吞吐量                                                |

在另一个终端激活同一环境，回到仓库根目录，运行 `tensorboard --logdir runs` 查看曲线。

### 独立评估

[评估脚本](evaluate.py)默认对原有五种对手各打 100 局，使用相同种子配对换边。用 `--opponents new` 评估 63 种新组合，`all` 评估全部 68 种，`training` 评估 14 种训练对手，`holdout` 评估 14 种不参与训练的 `07-*`，也可列出指定对手。双方各性能参数默认有 ±10% 随机扰动，`--jitter 0` 可恢复固定性能。每种对手各打 `--games` 局，建议用偶数。可用 `--csv` 导出到新文件，已存在的文件不会被覆盖。

```bash
python evaluate.py runs/strategy-v7/best.pt --games 100 --seed 42
python evaluate.py runs/strategy-v7/best.pt --games 100 --seed 42 --opp-perf 1.3
python evaluate.py runs/strategy-v7/best.pt --opponents new --games 10 --csv runs/stages.csv
python evaluate.py runs/strategy-v7/best.pt --opponents holdout --games 20
python evaluate.py runs/strategy-v7/best.pt --opponents planner 05-strict-builder 05-opportunistic-adaptive --games 20
```

[分阶段指标](simulation/metrics.py)均从被评估方看。独立评估还保留双方均分、全塔分布和翻转次数。无样本时终端显示 `—`，CSV 留空。

| 字段 | 统计口径 |
| --- | --- |
| `unlock_s`、`pick_s`、`place_s` | 本方在争夺阶段解锁、接取、成功安放的平均比赛时刻，单位秒，各自只统计事件发生的局 |
| `stone_rate`、`claimed`、`lost` | 本方安放局数占全部对局的比例、本方安放局数、对方安放局数 |
| `stone_diff`、`post_net` | 任一方安放且已计入五色石得分时的分差，以及此后分差的变化。无人安放时两项均留空 |
| `win_after_stone`、`comeback` | 本方安放后的胜率、对方安放后的翻盘率，分母分别为 `claimed` 和 `lost` |
| `last30_net`、`final_diff` | 最后 30 秒的分差变化、终局分差，均含 TR 得分 |
| `win_rate`、`draw_rate` | 直接获胜、待裁判的比例。分阶段表的胜率只计获胜局，选模排名仍将待裁判计为半胜 |

若要排查两车长时间互相卡位，可单独运行以下命令。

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

**对战和训练**使用[代理前端](simulation/frontends/surrogate.py)。它对每座塔的塔基、中段和塔顶分别计算可见比例，考虑相机位置、俯仰角、水平与垂直视场（69.54° × 42.64°）、8 m 距离上限和 L2 平台遮挡。对手、中央基座和传递区各用一个检测点，只检查水平视场、距离和平台遮挡，因此可能被判为可见却超出渲染画面，面板会标注「画面外」。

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
