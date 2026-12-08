# 仓库重组与 WorldState 接口（阶段 0–1）实现计划

> **状态：已完成并合入 `main`。** 完成后的修订：`WorldModel` 移到 `strategy/world_model.py`（决策部分），本机定位拆为 `sense/localizer.py`（视觉部分），`FrameDetections` / `SelfInfo` 等接口类型移到 `common/detections.py`。下文保留执行时的原貌，现行结构以设计文档为准。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把仓库拆成 `common / sense / strategy / simulation` 四个包，让决策层只通过 `WorldState` 看世界；仿真用无噪声的代理前端和简化后端产生 `WorldState`，同时加入云台相机、丢弃 / 还料动作和"随时重新决策"。

**Architecture:** 阶段 0 只搬家，行为不变。阶段 1 定义 `WorldState`（`common`）、`FrameDetections` / `SelfInfo` / `CameraRig`（`sense`），由 `simulation/frontends` 从仿真真值生成单帧检测，`sense/backend` 的 `WorldModel` 融合成 `WorldState`，`strategy` 的掩码、观测编码和网络只读 `WorldState`。仿真里的 `Agent` 负责决策时机（动作结束 / 前提失效 / 周期）和把策略输出交给执行器。

**Tech Stack:** Python 3.12（conda 环境 `WTR-27`）、numpy、PyTorch、pygame、pytest。

**Spec:** `docs/superpowers/specs/2026-12-08-worldstate-vision-design.md`（阶段 0、1 部分；第 5.1–5.3、6、10 节）

后续计划（不在本文件内）：阶段 2 完整后端；阶段 3 代理噪声与查找表；阶段 4–6 图像前端、检测器、校准。

## Global Constraints

- 所有命令在仓库根目录、`WTR-27` 环境里运行：`conda run -n WTR-27 python -m pytest ...`（下文简写为 `pytest ...`）。
- 坐标：毫米，原点在场地中心地面，`+X` 正北、`+Y` 正西；角度用弧度，航向 0 = 正北（+X），逆时针为正。
- 塔位编号只在 `common/field_layout.py` 定义。
- 依赖边界：`common` 只依赖标准库和 numpy；`sense` 只依赖 `common`；`strategy` 只依赖 `common` 和 torch；`simulation` 可依赖全部；根目录脚本可依赖全部。`sense` 与 `strategy` 互不 import。
- `WorldState` 中的颜色 / 队伍用绝对编号（`RED = 0`、`BLUE = 1`），红蓝镜像只在 `strategy/obs.py` 和 `strategy/actions.py` 做。
- 阈值：`THETA_SELECT = 0.1`、`THETA_ABORT = 0.05`；决策周期 `decision_period = 1.0` s；失败尝试耗时比例 `fail_time_ratio = 0.5`；丢弃暂停 `discard_pause_time = 10.0` s。
- 云台默认：安装高度（相对所在平台）500 mm，转角范围 ±π，最大角速度 π rad/s，竖直视场 42.7°，宽高比 16:9，帧率 10 Hz（每个 tick 一帧）。
- 高层动作 38 个；注视目标 17 个；`OBS_VERSION = 5`。
- 注释、文档、提交说明用中文；提交信息用 Conventional Commits，结尾附 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。

## Review Focus

1. 云台目标跨越 ±180° 时，应在限位内转过去，而不是瞬间跳到另一侧（任务 4 测试 `test_gimbal_respects_limits_across_rear`）。
2. 迟到的旧帧不能覆盖较新的观测（任务 8 测试 `test_older_frame_does_not_overwrite_newer`）。
3. 传递区满了还去还料：掩码应禁止，仿真里强行执行时应按失败尝试扣时间（任务 4 `test_return_into_full_transfer_fails_with_cost`，任务 6 `test_return_masked_when_transfer_full`）。
4. 周期性决策选出同一个动作时，不得重置路线和超时计时（任务 10 `test_same_macro_on_period_does_not_restart`）。
5. 从未见过对手时选"注视对手"，云台保持当前朝向、不报错（任务 9 `test_gaze_opponent_unknown_keeps_heading`）。

---

## 阶段 0：仓库重组（行为不变）

### Task 1: 拆出 `common`、`strategy`、`simulation.arena`

**Files:**
- Create: `common/__init__.py`、`strategy/__init__.py`、`sense/__init__.py`、`simulation/__init__.py`、`simulation/arena/__init__.py`
- Move（`git mv`）：
  - `worldsense/field_layout.py` → `common/field_layout.py`
  - `worldsense/field.py` → `common/field.py`
  - `worldsense/config.py` → `common/config.py`
  - `worldsense/sim.py` → `simulation/arena/sim.py`
  - `worldsense/match.py` → `simulation/arena/match.py`
  - `worldsense/pilot.py` → `simulation/arena/pilot.py`
  - `worldsense/baselines.py` → `simulation/arena/baselines.py`
  - `worldsense/perception.py` → `simulation/arena/perception.py`（阶段 1 删除）
  - `worldsense/obs.py` → `strategy/obs.py`
  - `worldsense/model.py` → `strategy/model.py`
  - `worldsense/ui.py` → `simulation/ui.py`
  - `worldsense/fonts.py` → `simulation/fonts.py`
  - `tests/test_sim.py` → `tests/simulation/test_arena.py`
  - `tests/test_ui.py` → `tests/simulation/test_ui.py`
  - `tests/test_obs.py` → `tests/strategy/test_obs.py`
  - `tests/test_model.py` → `tests/strategy/test_model.py`
- Create: `common/rules.py`、`strategy/actions.py`、`tests/test_layout.py`
- Modify: `play.py`、`train.py`、`evaluate.py`、`simulation/sim_field.py`、`simulation/sim_app.py`、`simulation/coverage_sweep.py`（只改 import）
- Delete: `worldsense/`

**Interfaces:**
- Produces:
  - `common/rules.py`：`BLOCK = "block"`、`TOP = "top"`、`construction_scores(cfg, towers, pedestal) -> list[int]`（从 `sim.py` 原样移来；`towers` 为带 `.blocks`、`.top` 的对象序列）、`protected(full_site_ids: list[int]) -> bool`（规则 3.6.1/3.6.2：≥2 座全塔且至少一座在公共建塔处）、`next_batch(cfg, delivered: dict, batch_idx: int) -> tuple[int, int, int] | None`（返回 `(地块数, 天空块数, 新 batch_idx)`，已送完返回 `None`；逻辑从 `Sim._tr` 的"跳过已送完品类"循环提取）。
  - `strategy/actions.py`：`N_SITES`、`WAIT`、`PICK_BLOCK`、`PICK_TOP`、`PLACE_BLOCK`、`PLACE_TOP`、`FLIP_TOP`、`PICK_STONE`、`PLACE_STONE`、`N_MACROS`、`MACRO_TIMEOUT`、`macro_name(m)`，以及从 `obs.py` 移来的 `MIRROR`、`to_real(team, m)`。
  - `simulation/arena/pilot.py` 保留 `primitive`、`macro_of`、`valid`、`mask`、`stands`、`links`、`path`、`Pilot`，从 `strategy.actions` import 编号常量。
  - `Sim._tr`、`Sim._check_protection` 改为调用 `next_batch`、`protected`。
- 本阶段 `strategy/obs.py` 仍 import `simulation`（暂时违反边界，任务 11 修复）。

- [ ] **Step 1: 写 `tests/test_layout.py`**

```python
import importlib, pathlib

def test_worldsense_package_is_gone():
    assert not (pathlib.Path(__file__).parents[1] / "worldsense").exists()

def test_new_modules_import():
    for name in ("common.field", "common.field_layout", "common.config", "common.rules",
                 "strategy.actions", "strategy.obs", "strategy.model",
                 "simulation.arena.sim", "simulation.arena.match", "simulation.arena.pilot",
                 "simulation.arena.baselines", "simulation.ui", "simulation.fonts"):
        importlib.import_module(name)

def test_rules_helpers():
    from common.config import Config
    from common.rules import next_batch, protected
    from common.field import SITES
    own = [s.id for s in SITES if s.owner is not None]
    public = [s.id for s in SITES if s.owner is None]
    assert not protected(own[:2])
    assert protected([own[0], public[0]])
    c = Config()
    assert next_batch(c, {"block": 0, "top": 0}, 0) == (2, 0, 1)
    assert next_batch(c, {"block": c.blocks_per_team, "top": c.tops_per_team}, 0) is None
```

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/test_layout.py -v`
Expected: FAIL（`worldsense` 仍存在、`common` 不存在）

- [ ] **Step 3: 搬移文件、拆出 `common/rules.py` 与 `strategy/actions.py`、改 import**

用 `git mv` 保留历史。`sim_field.py` 里的 `from worldsense.field import ...` 改为 `from common.field import ...`（`sys.path` 处理留到任务 2）。`sim_app.py`、`coverage_sweep.py` 的 `worldsense.fonts` 改为 `simulation.fonts`。

- [ ] **Step 4: 运行全部测试**

Run: `pytest -q`
Expected: 原有 100 个测试 + `tests/test_layout.py` 全部通过

- [ ] **Step 5: 手动冒烟**

Run: `conda run -n WTR-27 python evaluate.py l2 --games 2` 与 `SDL_VIDEODRIVER=dummy conda run -n WTR-27 python -c "from simulation.ui import Game"`
Expected: 正常打印统计；import 成功

- [ ] **Step 6: Commit**

```bash
git add -A common strategy sense simulation tests play.py train.py evaluate.py
git commit -m "refactor: 按 common/sense/strategy/simulation 重组仓库"
```

### Task 2: `simulation` 场景与工具包化，更新文档

**Files:**
- Create: `simulation/scene/__init__.py`、`simulation/tools/__init__.py`
- Move：`simulation/sim_field.py` → `simulation/scene/sim_field.py`；`simulation/camera_frame.py` → `simulation/scene/camera_frame.py`；`simulation/sim_app.py` → `simulation/tools/sim_app.py`；`simulation/coverage_sweep.py` → `simulation/tools/coverage_sweep.py`；`simulation/test_simulation.py` → `tests/simulation/test_scene_tools.py`
- Modify: `README.md`、`simulation/README.md`、`simulation/README_仿真工具使用说明.md`

**Interfaces:**
- Produces: `simulation.scene.sim_field`（`Field`、`Camera`、`TowerState`、`tower_visibility`…，名称不变）、`simulation.scene.camera_frame.render_camera_frame`。工具运行方式 `python -m simulation.tools.sim_app`、`python -m simulation.tools.coverage_sweep`。

- [ ] **Step 1: 在 `tests/test_layout.py` 增加测试**

```python
def test_scene_has_no_sys_path_hack():
    src = (pathlib.Path(__file__).parents[1] / "simulation/scene/sim_field.py").read_text(encoding="utf-8")
    assert "sys.path" not in src

def test_capture_dir_stays_under_simulation():
    from simulation.tools import sim_app
    assert sim_app.CAPTURE_DIR == pathlib.Path(__file__).parents[1] / "simulation" / "captures"
```

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/test_layout.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 搬移并改为包内 import**

去掉 `sim_field.py` 的 `PROJECT_ROOT` / `sys.path` 代码；`camera_frame.py`、`sim_app.py`、`coverage_sweep.py`、测试改用 `from simulation.scene.sim_field import ...`。`CAPTURE_DIR` 改为 `Path(__file__).resolve().parents[1] / "captures"`。`coverage_sweep.py --out` 的默认值改为 `simulation/` 目录（`Path(__file__).resolve().parents[1]`），使示例 CSV / PNG 的位置不变。

- [ ] **Step 4: 更新 README**

根 README 的"代码结构"表改成四个包；`simulation/README*.md` 中的 `python sim_app.py ...` 全部改为 `python -m simulation.tools.sim_app ...`（在仓库根目录运行），`coverage_sweep` 同理，并把 `worldsense/field_layout.py` 引用改为 `common/field_layout.py`。

- [ ] **Step 5: 运行全部测试与工具冒烟**

Run: `pytest -q` 与 `conda run -n WTR-27 python -m simulation.tools.sim_app --shot /tmp/claude-shot.png --cameras 1 --dist 800`
Expected: 全部通过；生成截图

- [ ] **Step 6: Commit**

```bash
git add -A simulation tests README.md
git commit -m "refactor(simulation): 场景与相机工具改为包，统一 import"
```

---

## 阶段 1：WorldState 接口与决策解耦

### Task 3: 数据结构（`WorldState`、`FrameDetections`、`SelfInfo`、`CameraRig`）

**Files:**
- Create: `common/worldstate.py`、`sense/detections.py`、`sense/rig.py`
- Modify: `common/rules.py`（塔状态枚举）
- Test: `tests/common/test_worldstate.py`、`tests/sense/test_detections.py`

**Interfaces:**
- Produces（`common/rules.py`）：
  - `TOWER_STATES: tuple[tuple[tuple[int, ...], int | None], ...]`：15 个合法状态 `(blocks, top)`，顺序固定为：空；1 块（红、蓝）；2 块（红红、红蓝、蓝红、蓝蓝）；再对这 4 种 2 块组合各加塔顶红、塔顶蓝。`N_TOWER_STATES = 15`。
  - `tower_state_index(blocks: tuple, top: int | None) -> int`。
- Produces（`common/worldstate.py`，均为 `@dataclass`，数组字段用 `np.ndarray`）：
  - `Holding(blocks: np.ndarray[3], top: float, stone: float)`：`blocks[k]` = 手持 k 个地块的概率；`top`、`stone` 为持有概率。`Holding.known(n_blocks: int, top: bool, stone: bool) -> Holding`。
  - `MacroStatus(macro: int, gaze: int, status: str, started: float, ended: float | None)`，`status ∈ {"running", "ok", "failed", "aborted"}`。
  - `SelfState(x, y, yaw, pose_cov: np.ndarray[3,3], level: int, holding: Holding, gimbal: float, gaze: int, current: MacroStatus | None, last: MacroStatus | None, perf: dict[str, float])`。`gimbal` 为相对车头的转角。
  - `Supply(blocks: float, tops: float, stock_age: float | None, tr_blocks_left: float, tr_tops_left: float, next_delivery: float, unlocked: float, stone_eta: float | None, stone_ready: float)`。
  - `OpponentState(visible: bool, last_seen: float | None, x: float | None, y: float | None, pos_cov: np.ndarray[2,2] | None, vx: float, vy: float, level: int | None, holding: Holding, perf: dict[str, float], perf_conf: dict[str, float], intent: np.ndarray[N_INTENTS], eta: np.ndarray[N_INTENTS])`。`N_INTENTS = 35`（10 塔位 × {放块、放塔顶、翻转} + {取料、还料、取五色石、放五色石、其他}），`eta` 未知处为 `nan`。
  - `TowerBelief(probs: np.ndarray[15], last_seen: float | None)`，含 `p_open() -> float`（块数 < 2 且无塔顶）、`p_ready_for_top() -> float`（正好 2 块且无塔顶）、`p_top(team) -> float`。
  - `WorldState(t: float, t_remaining: float, team: int, me: SelfState, supply: Supply, opponent: OpponentState, towers: tuple[TowerBelief, ...], pedestal: np.ndarray[3], score: np.ndarray[2], score_std: float)`；`pedestal` 顺序为 无 / 红 / 蓝；`score` 为 `[本方, 对方]` 期望分。`WorldState.initial(team: int, cfg, x: float, y: float, yaw: float) -> WorldState`：开局状态（塔位全空且 `last_seen=None`、意图均匀、对手未见）。
- Produces（`sense/rig.py`）：`CameraRig(mount_height=500.0, mount_forward=0.0, mount_left=0.0, pan_limit=math.pi, pan_speed=math.pi, pitch=0.0, fov_v=math.radians(42.7), aspect=16/9, resolution=(640, 360), rate=10.0, self_view_pan=math.pi)`，属性 `fov_h`。
- Produces（`sense/detections.py`）：
  - `Localization(t, x, y, yaw, cov: np.ndarray[3,3])`
  - `TowerObs(site_id: int, visible: tuple[float, float, float], base: np.ndarray[3], middle: np.ndarray[3], top: np.ndarray[4])`：`base`/`middle` 顺序 无 / 红 / 蓝；`top` 顺序 无 / 红面朝上 / 蓝面朝上 / 侧面朝上。
  - `PedestalObs(probs: np.ndarray[3])`
  - `TransferObs(owner: int, blocks: np.ndarray, tops: np.ndarray, stone: float)`：`blocks[k]`/`tops[k]` 为数量为 k 的概率，长度 `transfer_capacity + 1`。
  - `MoverObs(x, y, cov: np.ndarray[2,2], level: int, size: float, score: float, holding: Holding | None)`，`level` 0 = 地面、1 = L1、2 = L2。
  - `FrameDetections(t: float, camera: str, localization: Localization | None, towers: list[TowerObs], pedestal: PedestalObs | None, transfers: list[TransferObs], movers: list[MoverObs], self_holding: Holding | None)`
  - `Odometry(t0, t1, dx, dy, dyaw)`（机体坐标系增量）
  - `ActionRecord(action: tuple, t_start: float, t_end: float, ok: bool)`
  - `SelfInfo(t: float, team: int, odometry: Odometry | None, level: int, gimbal: float, gaze: int, current: MacroStatus | None, last: MacroStatus | None, finished: list[ActionRecord], perf: dict[str, float])`

- [ ] **Step 1: 写失败测试**

```python
# tests/common/test_worldstate.py
from common.rules import N_TOWER_STATES, TOWER_STATES, tower_state_index
from common.worldstate import Holding, WorldState
from common.config import Config
from common.field import RED, BLUE

def test_tower_states_are_the_15_legal_ones():
    assert N_TOWER_STATES == len(set(TOWER_STATES)) == 15
    assert TOWER_STATES[0] == ((), None)
    for blocks, top in TOWER_STATES:
        assert top is None or len(blocks) == 2
        assert tower_state_index(blocks, top) == TOWER_STATES.index((blocks, top))

def test_initial_world_state():
    ws = WorldState.initial(RED, Config(), -1300.0, 2500.0, 0.0)
    assert len(ws.towers) == 10
    assert all(tb.probs[0] == 1 and tb.last_seen is None for tb in ws.towers)
    assert ws.towers[0].p_open() == 1 and ws.towers[0].p_ready_for_top() == 0
    assert ws.opponent.last_seen is None and abs(ws.opponent.intent.sum() - 1) < 1e-9
    assert ws.pedestal.tolist() == [1, 0, 0]

def test_holding_known():
    h = Holding.known(1, True, False)
    assert h.blocks.tolist() == [0, 1, 0] and h.top == 1 and h.stone == 0
```

```python
# tests/sense/test_detections.py
import math
import pytest
from sense.rig import CameraRig

def test_default_rig_matches_spec():
    rig = CameraRig()
    assert rig.mount_height == 500 and rig.pan_limit == math.pi and rig.pan_speed == math.pi
    assert math.degrees(rig.fov_h) == pytest.approx(70.0, abs=1.0)
```

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/common tests/sense -v`
Expected: FAIL（ImportError）

- [ ] **Step 3: 实现上述数据结构**

- [ ] **Step 4: 运行，确认通过**

Run: `pytest tests/common tests/sense -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add common sense tests/common tests/sense
git commit -m "feat(common,sense): 定义 WorldState 与单帧检测数据结构"
```

### Task 4: 仿真规则：云台、丢弃、还料、失败尝试

**Files:**
- Modify: `simulation/arena/sim.py`、`common/config.py`
- Test: `tests/simulation/test_arena.py`

**Interfaces:**
- Consumes: `CameraRig`（任务 3）
- Produces:
  - `Config` 新增：`fail_time_ratio = 0.5`、`discard_pause_time = 10.0`、`return_time = 2.0`、`decision_period = 1.0`；删除 `camera_height`、`observation_half_life`（移到 `CameraRig` / 后端）。
  - `Robot` 新增 `gimbal: float = 0.0`（相对车头）、`gimbal_self: bool = False`（是否正对本机载物位）；`heading` 保持现有语义（最近移动方向）。
  - `Command` 新增 `gimbal: float | None = None`：期望的相机**绝对**方位角；`None` 表示保持。另有 `gimbal_self: bool = False`：转向本机载物位（转角 = `rig.self_view_pan`）。
  - `Sim.__init__(cfg=None, seed=None, perf=(1.0, 1.0), rig=None)`；`Sim.camera_bearing(team) -> float`（车头方位 + 云台转角）。
  - 原子动作新增 `("discard",)`、`("return", BLOCK | TOP)`、内部 `("fail", a)`。
  - `Sim.positioned(team, a) -> bool`：只检查位置、平台、忙闲（站位 / 距离 / 平台条件）；`Sim.can(team, a)` = `positioned` 且目标与手持物条件满足。
  - `Sim.start(team, a)`：未 `positioned` 返回 `False`；`positioned` 但不 `can` 时，进入 `("fail", a)`，耗时 `fail_time_ratio * duration(a)`，结束时记事件 `(t, team, a, False)`，返回 `True`。
  - `Sim.voided: list[int]`：每队作废的地块数。
  - 每个 tick 按 `Command.gimbal` 转动云台：沿限位内可达的方向，以不超过 `rig.pan_speed * dt` 的步长逼近，转角夹在 `[-pan_limit, pan_limit]`。`Command.gimbal_self=True` 时转向 `rig.self_view_pan`，与之相差 < 5° 后 `robot.gimbal_self = True`；收到其他云台指令时置为 `False`。
  - 车头航向保持现有语义（最近一次移动方向）。设计文档第 10 节第 5 条的"独立车头航向与转向速度"推迟实现：云台可转 ±π，车头朝向在阶段 1 不影响可见性，也不影响动作判定。

- [ ] **Step 1: 写失败测试（加到 `tests/simulation/test_arena.py`，沿用其中的 `ready` / `do` 助手）**

```python
def test_discard_voids_block_and_pauses():
    sim = ready(items=[BLOCK])
    t0 = sim.t
    assert do(sim, RED, ("discard",))
    assert sim.robots[RED].items == [] and sim.voided[RED] == 1
    assert sim.t - t0 == pytest.approx(sim.cfg.discard_pause_time, abs=sim.cfg.dt)

def test_top_and_stone_cannot_be_discarded():
    sim = ready(items=[TOP])
    assert not sim.can(RED, ("discard",))

def test_return_puts_item_back_into_transfer():
    sim = ready(items=[TOP])
    r = sim.robots[RED]
    r.x, r.y = stands(sim, RED, ("pick", TOP))[0][1:]
    assert do(sim, RED, ("return", TOP))
    assert sim.transfer[RED][TOP] == 1 and r.items == [] and sim.delivered[RED][TOP] == 0

def test_return_into_full_transfer_fails_with_cost():
    sim = ready(items=[BLOCK])
    r = sim.robots[RED]
    r.x, r.y = stands(sim, RED, ("pick", BLOCK))[0][1:]
    sim.transfer[RED][BLOCK] = sim.cfg.transfer_capacity
    t0 = sim.t
    assert sim.start(RED, ("return", BLOCK))
    while r.action is not None:
        sim.step({})
    assert sim.events[-1][2:] == (("return", BLOCK), False)
    assert sim.t - t0 == pytest.approx(0.5 * sim.cfg.return_time, abs=sim.cfg.dt)
    assert r.items == [BLOCK]

def test_failed_attempt_costs_half_the_action():
    sim = ready(items=[BLOCK], near=4)
    sim.towers[4] = Tower([BLUE, BLUE])
    t0 = sim.t
    assert sim.start(RED, ("place", 4))
    while sim.robots[RED].action is not None:
        sim.step({})
    assert not sim.events[-1][3]
    assert sim.t - t0 == pytest.approx(0.5 * sim.cfg.place_middle_time, abs=sim.cfg.dt)  # 塔上已有块，按中段计时

def test_not_positioned_does_not_start():
    sim = ready(items=[BLOCK])
    assert not sim.start(RED, ("place", 4))

def test_gimbal_turns_at_limited_speed():
    sim = ready()
    r = sim.robots[RED]
    body = math.atan2(r.heading[1], r.heading[0])
    sim.step({RED: Command(gimbal=body + math.pi / 2)})
    assert r.gimbal == pytest.approx(math.pi * sim.cfg.dt)

def test_gimbal_respects_limits_across_rear():
    sim = ready()
    r = sim.robots[RED]
    body = math.atan2(r.heading[1], r.heading[0])
    r.gimbal = math.pi - 0.05
    sim.step({RED: Command(gimbal=body - math.pi + 0.05)})   # 目标在背后另一侧
    assert r.gimbal < math.pi - 0.05                          # 往回转，不越过 ±π
```

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/simulation/test_arena.py -v`
Expected: 新测试 FAIL，旧测试 PASS

- [ ] **Step 3: 实现**

`("return", item)` 的前提：L1、靠近本方传递区（同 `pick`）、手里有该物品、传递区总数 < `transfer_capacity`。`("discard",)` 的前提：手里有地块，任何位置都可执行。`stands` 为 `return` 返回与 `pick` 相同的站位。`action_perf_key` 不覆盖 `discard` / `return`，`Sim.duration` 对它们分别返回 `discard_pause_time`、`return_time`（不受性能系数影响）。

- [ ] **Step 4: 运行全部测试**

Run: `pytest -q`
Expected: 全部 PASS（旧测试中依赖 `start` 返回 `False` 来表示"不可行"的地方，按新语义改为检查 `positioned` / 事件结果）

- [ ] **Step 5: Commit**

```bash
git add common/config.py simulation/arena/sim.py tests/simulation/test_arena.py
git commit -m "feat(simulation): 加入云台、丢弃与还料动作，失败尝试计时"
```

### Task 5: 动作空间扩展与注视目标

**Files:**
- Modify: `strategy/actions.py`、`simulation/arena/pilot.py`
- Test: `tests/strategy/test_actions.py`

**Interfaces:**
- Produces（`strategy/actions.py`）：
  - 编号：现有 35 个不变，追加 `DISCARD_BLOCK = 35`、`RETURN_BLOCK = 36`、`RETURN_TOP = 37`，`N_MACROS = 38`。
  - 注视目标：`GAZE_AUTO = 0`、`GAZE_SITE = 1`（`GAZE_SITE + i` 为塔位 i）、`GAZE_PEDESTAL = 11`、`GAZE_OWN_TRANSFER = 12`、`GAZE_OPP_TRANSFER = 13`、`GAZE_OPPONENT = 14`、`GAZE_SELF = 15`、`GAZE_SCAN = 16`、`N_GAZES = 17`；`gaze_name(g)`。
  - `to_real(team, m)`（新动作不随镜像变化）、`gaze_to_real(team, g)`（只有塔位目标按 `MIRROR` 变换）。
  - `Decision = NamedTuple("Decision", [("macro", int), ("gaze", int)])`，`gaze` 默认 `GAZE_AUTO`。
- Produces（`simulation/arena/pilot.py`）：`primitive(m)` 对新动作返回 `("discard",)`、`("return", BLOCK)`、`("return", TOP)`；`macro_of(a)` 反向映射。

- [ ] **Step 1: 写失败测试**

```python
# tests/strategy/test_actions.py
from common.field import RED, BLUE
from strategy.actions import (DISCARD_BLOCK, GAZE_SITE, GAZE_SELF, N_GAZES, N_MACROS, RETURN_TOP,
                              MIRROR, gaze_to_real, to_real, macro_name)
from simulation.arena.pilot import macro_of, primitive

def test_sizes():
    assert N_MACROS == 38 and N_GAZES == 17

def test_new_macros_round_trip():
    for m in range(N_MACROS):
        assert primitive(m) is None or macro_of(primitive(m)) == m
    assert macro_name(DISCARD_BLOCK) == "DISCARD_BLOCK"

def test_mirroring_is_a_permutation():
    for team in (RED, BLUE):
        assert sorted(to_real(team, m) for m in range(N_MACROS)) == list(range(N_MACROS))
        assert sorted(gaze_to_real(team, g) for g in range(N_GAZES)) == list(range(N_GAZES))
    assert gaze_to_real(BLUE, GAZE_SITE + 1) == GAZE_SITE + MIRROR[1]
    assert gaze_to_real(BLUE, GAZE_SELF) == GAZE_SELF and to_real(BLUE, RETURN_TOP) == RETURN_TOP
```

（`WAIT` 的 `primitive` 为 `None`，所以第二个测试里允许 `None`。）

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/strategy/test_actions.py -v`
Expected: FAIL

- [ ] **Step 3: 实现**

- [ ] **Step 4: 运行全部测试**

Run: `pytest -q`
Expected: 全部 PASS（`strategy/model.py` 的 `N_MACROS` 变为 38，旧观测编码的 `MACRO_DIM` 随之变化，`OBS_VERSION` 在任务 11 统一升级）

- [ ] **Step 5: Commit**

```bash
git add strategy/actions.py simulation/arena/pilot.py tests/strategy/test_actions.py
git commit -m "feat(strategy): 新增丢弃与还料高层动作和云台注视目标"
```

### Task 6: 基于 `WorldState` 的可行概率与动作掩码

**Files:**
- Create: `strategy/mask.py`
- Test: `tests/strategy/test_mask.py`

**Interfaces:**
- Consumes: `WorldState`、`TowerBelief`、`Holding`（任务 3）；动作编号（任务 5）
- Produces:
  - `THETA_SELECT = 0.1`、`THETA_ABORT = 0.05`
  - `feasibility(ws: WorldState, m: int, cfg) -> float`：前提同时成立的概率，按设计文档 5.3 的前提表计算，各项视为独立相乘。手里有空余携带位的概率 = `(1 - stone) * (P(0 块) + P(1 块) * (1 - top))`。对方专属建塔处的放置类动作恒为 0。`WAIT` 恒为 1。
  - `mask(ws, cfg) -> np.ndarray[bool]`（长度 38，绝对编号）= `feasibility >= THETA_SELECT`
  - `premise_failed(ws, m, cfg) -> bool` = `feasibility < THETA_ABORT`

- [ ] **Step 1: 写失败测试**

测试用 `WorldState.initial` 构造后再改字段（写一个本文件内的 `ws_with(**kw)` 助手）。

```python
def test_place_block_needs_block_in_hand_and_open_tower():
    ws = ws_with(holding=Holding.known(1, False, False))
    assert feasibility(ws, PLACE_BLOCK + 4, CFG) == 1
    ws.towers[4].probs[:] = 0; ws.towers[4].probs[tower_state_index((BLUE, BLUE), None)] = 1
    assert feasibility(ws, PLACE_BLOCK + 4, CFG) == 0
    assert premise_failed(ws, PLACE_BLOCK + 4, CFG)

def test_probabilities_multiply():
    ws = ws_with(holding=Holding(np.array([0.5, 0.5, 0.0]), 0.0, 0.0))
    ws.towers[4].probs[:] = 0
    ws.towers[4].probs[0] = 0.4; ws.towers[4].probs[tower_state_index((BLUE, BLUE), None)] = 0.6
    assert feasibility(ws, PLACE_BLOCK + 4, CFG) == pytest.approx(0.5 * 0.4)

def test_hysteresis_between_select_and_abort():
    ws = ws_with(holding=Holding(np.array([0.92, 0.08, 0.0]), 0.0, 0.0))
    m = PLACE_BLOCK + 4
    assert not mask(ws, CFG)[m] and not premise_failed(ws, m, CFG)   # 0.08 介于两阈值之间

def test_opponent_exclusive_site_is_never_feasible():
    opp_site = next(s.id for s in SITES if s.owner == BLUE)
    ws = ws_with(holding=Holding.known(1, False, False))
    assert feasibility(ws, PLACE_BLOCK + opp_site, CFG) == 0

def test_discard_and_return():
    ws = ws_with(holding=Holding.known(1, True, False))
    assert feasibility(ws, DISCARD_BLOCK, CFG) == 1
    ws.supply.blocks, ws.supply.tops = CFG.transfer_capacity - 1, 0
    assert feasibility(ws, RETURN_TOP, CFG) == 1

def test_return_masked_when_transfer_full():
    ws = ws_with(holding=Holding.known(1, False, False))
    ws.supply.blocks, ws.supply.tops = CFG.transfer_capacity, 0
    assert not mask(ws, CFG)[RETURN_BLOCK]

def test_flip_needs_room():
    ws = ws_with(holding=Holding.known(2, False, False))
    ws.towers[4].probs[:] = 0; ws.towers[4].probs[tower_state_index((RED, RED), BLUE)] = 1
    assert feasibility(ws, FLIP_TOP + 4, CFG) == 0
```

传递区"有物品 / 没满"的概率在阶段 1 由期望数量判定（`supply.blocks >= 1` 为 1，否则 0；`blocks + tops < capacity` 为 1，否则 0），阶段 2 改为分布。

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/strategy/test_mask.py -v`
Expected: FAIL

- [ ] **Step 3: 实现**

- [ ] **Step 4: 运行，确认通过**

Run: `pytest tests/strategy/test_mask.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mask.py tests/strategy/test_mask.py
git commit -m "feat(strategy): 按 WorldState 计算动作可行概率与掩码"
```

### Task 7: 无噪声代理前端与 `SelfInfo` 生成

**Files:**
- Create: `simulation/frontends/__init__.py`、`simulation/frontends/surrogate.py`、`simulation/frontends/self_info.py`
- Test: `tests/simulation/test_surrogate.py`

**Interfaces:**
- Consumes: `Sim`（任务 4）、`CameraRig`、`FrameDetections` 等（任务 3）
- Produces:
  - `SurrogateFrontend(rig: CameraRig)`，`observe(sim, team) -> list[FrameDetections]`：每个 tick 一帧，`camera="gimbal"`。
    - 相机正对本机载物位（`robot.gimbal_self`）时，只输出 `self_holding`（真值），其他字段为空。
    - 否则：可见性 = 目标方位与 `sim.camera_bearing(team)` 夹角 ≤ `rig.fov_h / 2` 且距离 ≤ 8000 mm 且通过 L2 平台遮挡判断（移植 `perception._visible`，相机高度用 `rig.mount_height`）。塔位检测点高度、基座高度、对手高度沿用 `perception.py` 的取值。
    - 可见塔位输出 one-hot 的 `TowerObs`（`visible = (1, 1, 1)`）；可见基座输出 `PedestalObs`；可见的任一方传递区输出 one-hot 的 `TransferObs`；对方 BR 可见时输出一个 `MoverObs`（`cov` 为零矩阵、`score = 1`、`holding = None`）。
    - `localization` 每帧都给真值、协方差为零（阶段 3 加噪声）。
  - `SelfInfoSource()`，`make(sim, team, pilot) -> SelfInfo`（`gaze` 取自 `pilot` 当前的注视目标）：里程计为上次调用以来的真值位移（换到机体坐标系，无噪声）；`finished` 为上次调用以来本队在 `sim.events` 中结束的原子动作（`fail` 记为原动作、`ok=False`）；`current` / `last` 取自 `pilot`；`perf` 为 `sim.param` 的值。

- [ ] **Step 1: 写失败测试**

```python
def test_tower_in_fov_is_seen_and_behind_is_not():
    sim = ready_at(RED, x=2200, y=900, level=1)       # 4 号塔位在正北偏东
    aim(sim, RED, SITES[4])                           # 让相机正对 4 号
    sim.towers[4] = Tower([BLUE])
    det = SurrogateFrontend(CameraRig()).observe(sim, RED)[0]
    obs = {o.site_id: o for o in det.towers}
    assert obs[4].base.tolist() == [0, 0, 1] and obs[4].middle.tolist() == [1, 0, 0]
    aim(sim, RED, angle_offset=math.pi)               # 背对
    det = SurrogateFrontend(CameraRig()).observe(sim, RED)[0]
    assert 4 not in {o.site_id for o in det.towers}

def test_narrow_fov_excludes_side_targets():
    # 目标与相机方位夹角 50°（> 35°）时看不到
    ...

def test_l2_blocks_l1_target_behind_it():
    # 移植自旧 test_l2_blocks_l1_opponent_in_front：对手在 L2 平台另一侧的 L1 上，看不到
    ...

def test_self_view_reports_only_holding():
    sim = ready_at(RED, items=[BLOCK, TOP])
    sim.robots[RED].gimbal_self = True
    det = SurrogateFrontend(CameraRig()).observe(sim, RED)[0]
    assert det.towers == [] and det.movers == []
    assert det.self_holding.blocks.tolist() == [0, 1, 0] and det.self_holding.top == 1

def test_self_info_reports_finished_actions_once():
    ...  # 放块成功后，第一次 make() 含一条 ok=True 的 ActionRecord，第二次不含
```

`ready_at`、`aim` 为测试内助手：前者复用 `tests/simulation/test_arena.py` 的 `ready` 思路，后者直接设置 `robot.heading` 与 `robot.gimbal` 使 `camera_bearing` 指向目标。省略号处的测试按旁注实现，断言写成与第一、四个测试同样具体。

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/simulation/test_surrogate.py -v`
Expected: FAIL

- [ ] **Step 3: 实现**

- [ ] **Step 4: 运行，确认通过**

Run: `pytest tests/simulation/test_surrogate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add simulation/frontends tests/simulation/test_surrogate.py
git commit -m "feat(simulation): 无噪声代理前端与 SelfInfo 生成"
```

### Task 8: 简化后端 `WorldModel`

**Files:**
- Create: `sense/backend/__init__.py`、`sense/backend/world_model.py`
- Test: `tests/sense/test_world_model.py`

**Interfaces:**
- Consumes: 任务 3 的全部数据结构；`common.rules`（`TOWER_STATES`、`construction_scores`、`protected`、`next_batch`）；`common.config.Config`
- Produces: `WorldModel(team: int, cfg: Config, rig: CameraRig, start: tuple[float, float, float])`
  - `update_self(info: SelfInfo) -> None`
  - `update(det: FrameDetections) -> None`
  - `state() -> WorldState`
  - 语义（阶段 1 简化版，接口在阶段 2 保持不变）：
    - **时间戳**：每个对象（每座塔、基座、各传递区、对手、手持物、位姿）各自记录最近一次观测的时刻，只有更新的观测才覆盖。里程计按 `t0` 排序积分，比已积分时刻早超过 0.5 s 的丢弃。
    - **位姿**：有 `localization` 时取其值；否则在上次位姿上积分里程计。平台取 `SelfInfo.level`。
    - **塔位**：观测到时设为观测各层 argmax 对应状态的 one-hot（`top` 为"侧面朝上"时按无塔顶处理），`last_seen = det.t`；未观测时保持。
    - **基座、对手**：同"最新观测"。对手取 `level ≥ 1` 且满足 `common.field.legal(1 - team, ...)` 的 `MoverObs` 中得分最高者；速度由相邻两次观测差分。`intent` 阶段 1 恒为均匀、`eta` 为 `nan`，`perf` 为 `cfg` 标称值、`perf_conf` 为 0。
    - **本机手持物**：由 `finished` 中成功的 `pick` / `place` / `top` / `discard` / `return` / `pick_stone` / `stone` 增减；有 `self_holding` 时以它为准。
    - **本方补给**：内部按 `next_batch` 复现 TR 送料表（含容量等待、解锁后为取五色石延后 `stone_fetch_time`），减去本机成功取料、加上本机成功还料；有本方 `TransferObs` 时以观测为准。`unlocked` 由塔位 argmax 状态按 `protected` 计算（0 或 1）；`stone_eta` = 首次判定解锁的时刻 + `stone_fetch_time`；`stone_ready` 在观测到五色石或时刻已过 `stone_eta` 且尚未取走时为 1。
    - **比分**：由塔位与基座 argmax 状态按 `construction_scores` 计算；搬运分本方按自己复现的 TR 送达数，对方假设与本方同一送料表（忽略容量等待）。`score_std = 0`。

- [ ] **Step 1: 写失败测试**

```python
def test_tower_takes_latest_observation():
    wm = WorldModel(RED, CFG, CameraRig(), START)
    wm.update(frame(t=1.0, towers=[tower_obs(4, base="blue")]))
    tb = wm.state().towers[4]
    assert tb.probs[tower_state_index((BLUE,), None)] == 1 and tb.last_seen == 1.0

def test_older_frame_does_not_overwrite_newer():
    wm = WorldModel(RED, CFG, CameraRig(), START)
    wm.update(frame(t=2.0, towers=[tower_obs(4, base="blue", middle="red")]))
    wm.update(frame(t=1.5, towers=[tower_obs(4, base="blue")]))
    assert wm.state().towers[4].probs[tower_state_index((BLUE, RED), None)] == 1

def test_unseen_tower_keeps_last_state():
    ...  # t=1 看到 4 号有塔基；之后只有不含 4 号的帧；state() 仍为塔基、last_seen=1.0

def test_holding_follows_own_actions_and_self_view():
    wm = WorldModel(RED, CFG, CameraRig(), START)
    wm.update_self(info(t=8.0, finished=[ActionRecord(("pick", BLOCK), 6.5, 8.0, True)]))
    assert wm.state().me.holding.blocks.tolist() == [0, 1, 0]
    wm.update(frame(t=8.1, self_holding=Holding.known(0, False, False)))
    assert wm.state().me.holding.blocks.tolist() == [1, 0, 0]

def test_supply_follows_tr_schedule_and_picks():
    wm = WorldModel(RED, CFG, CameraRig(), START)
    wm.update_self(info(t=CFG.tr_first_delivery + 0.1))
    assert wm.state().supply.blocks == 2
    wm.update_self(info(t=9.0, finished=[ActionRecord(("pick", BLOCK), 7.5, 9.0, True)]))
    assert wm.state().supply.blocks == 1

def test_transfer_observation_overrides_schedule():
    ...  # 观测到本方传递区地块 0 个，supply.blocks 变为 0

def test_unlock_and_stone_eta():
    ...  # 观测到本方两座全塔（一座在公共区），unlocked == 1，stone_eta == 观测时刻 + stone_fetch_time

def test_pose_from_localization_then_odometry():
    ...  # 先给 localization (0, 0, 0)，再给 Odometry dx=100（机体前向），state().me.x == 100

def test_late_odometry_is_dropped():
    ...  # 已积分到 t=5.0，再来 t0=4.0 的里程计，位姿不变
```

`frame`、`tower_obs`、`info` 为测试内助手，分别构造 `FrameDetections`、one-hot 的 `TowerObs`、`SelfInfo`。省略号处按旁注写出具体断言。

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/sense/test_world_model.py -v`
Expected: FAIL

- [ ] **Step 3: 实现**

- [ ] **Step 4: 运行，确认通过**

Run: `pytest tests/sense/test_world_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sense/backend tests/sense/test_world_model.py
git commit -m "feat(sense): 简化版 WorldModel，按时间戳采用最新观测"
```

### Task 9: 执行器读 `WorldState`，加入云台瞄准

**Files:**
- Modify: `simulation/arena/pilot.py`
- Create: `simulation/arena/gimbal.py`
- Test: `tests/simulation/test_pilot.py`

**Interfaces:**
- Consumes: `WorldState`（任务 3）、`Decision` 与注视目标编号（任务 5）、`Sim.positioned` / `Command.gimbal`（任务 4）
- Produces:
  - `Pilot.set(sim, decision: Decision) -> bool`：`decision.macro` 与当前执行的相同则只更新注视目标并返回 `False`（继续执行，不重置路线、计时、`t0`）；否则切换并返回 `True`。
  - `Pilot.abort(sim) -> None`：中断当前动作，状态记为 `"aborted"`。
  - `Pilot.status` 属性：`current: MacroStatus | None`、`last: MacroStatus | None`。
  - `Pilot.command(sim, ws: WorldState) -> Command`：
    - 避让对手用 `ws.opponent`（`visible` 或 `last_seen` 在 3 s 内时，按其位置避让）；不再读 `sim.views`。
    - 到达操作位后，只要 `sim.positioned(team, a)` 就触发原子动作，由仿真判定成败；不再用真值的 `valid` 提前结束动作。`MACRO_TIMEOUT` 保留。
    - 输出的 `Command` 带上 `gimbal`（来自 `aim`）。
  - `simulation/arena/gimbal.py`：`aim(sim, team, ws: WorldState, gaze: int, pilot: Pilot) -> tuple[float | None, bool]`，返回 `(绝对方位角或 None, gimbal_self)`。
    - `GAZE_AUTO`：有路线时朝路线下一个点；在操作位时朝动作目标；否则 `None`。
    - 塔位 / 基座 / 本方或对方传递区：朝其坐标。
    - `GAZE_OPPONENT`：朝 `ws.opponent` 的位置；从未见过则 `None`。
    - `GAZE_SELF`：`(None, True)`。
    - `GAZE_SCAN`：以 `pan_speed` 在 ±`pan_limit` 间往复，用 `sim.t` 计算三角波相位。

- [ ] **Step 1: 写失败测试**

```python
def test_same_macro_keeps_route_and_clock():
    ...  # set(PLACE_BLOCK+4) 后走若干 tick，再 set 同一 macro：返回 False，route 与 t0 不变

def test_pilot_does_not_read_truth_to_end_macro():
    # 4 号塔真值已满，但 ws 认为可放：执行器照常走过去并尝试，最终事件失败
    ...

def test_gaze_site_points_camera_at_site():
    ...  # aim 返回的方位角等于机器人到 4 号塔位的方位角

def test_gaze_opponent_unknown_keeps_heading():
    ws = WorldState.initial(RED, Config(), *START_POSE)
    assert aim(sim, RED, ws, GAZE_OPPONENT, pilot) == (None, False)

def test_gaze_self_requests_self_view():
    assert aim(sim, RED, ws, GAZE_SELF, pilot) == (None, True)

def test_scan_sweeps_within_limits():
    ...  # 连续 40 个 tick 的 aim 方位角相对车头都在 ±pan_limit 内，且至少覆盖 ±π/2
```

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/simulation/test_pilot.py -v`
Expected: FAIL

- [ ] **Step 3: 实现**

- [ ] **Step 4: 运行，确认通过**

Run: `pytest tests/simulation/test_pilot.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add simulation/arena/pilot.py simulation/arena/gimbal.py tests/simulation/test_pilot.py
git commit -m "feat(simulation): 执行器改读 WorldState 并控制云台"
```

### Task 10: 决策循环（三种触发）、规则基线适配、删除 `Perception`

**Files:**
- Modify: `simulation/arena/match.py`、`simulation/arena/sim.py`、`simulation/arena/baselines.py`
- Delete: `simulation/arena/perception.py`
- Test: `tests/simulation/test_match.py`；修改 `tests/simulation/test_arena.py`

**Interfaces:**
- Consumes: `SurrogateFrontend`、`SelfInfoSource`（任务 7）、`WorldModel`（任务 8）、`Pilot` / `aim`（任务 9）、`premise_failed`（任务 6）
- Produces:
  - 策略协议：
    - `WorldState` 策略：可调用对象 `policy(ws: WorldState) -> Decision`。
    - 真值策略（规则基线）：带属性 `uses_truth = True`，调用 `policy(sim, team) -> int`，`Agent` 将其包装为 `Decision(m, GAZE_AUTO)`。
  - `Seat(team, cfg, rig, seed)`：每队一个，持有 `pilot`、`frontend`、`self_info`、`world`（`WorldModel`）、`last_decision: float`，方法 `sense(sim) -> WorldState`（生成本 tick 的 `SelfInfo` 与 `FrameDetections` 并喂给 `world`）、`needs_decision(sim, ws) -> str | None`：
    1. 机器人正在执行原子动作 → `None`；
    2. `pilot` 空闲 → `"ended"`；
    3. `premise_failed(ws, 当前动作)` → `"premise"`（同时 `pilot.abort`）；
    4. `sim.t - last_decision >= cfg.decision_period` → `"period"`；
    5. 否则 `None`。
  - `Match(cfg=None, seed=None, perf=(1.0, 1.0), rig=None)`：`pending() -> list[int]`（`needs_decision` 非空的队伍）、`world_state(team) -> WorldState`、`assign(team, decision: Decision)`、`run()`（推进到有队伍需要决策或比赛结束，每 tick：各队 `pilot.command` → `sim.step` → 各队 `seat.sense`）。
  - `Agent(team, policy, seed=None, rig=None)` 与 `play(policies, cfg=None, seed=None, perf=(1.0, 1.0), rig=None) -> Sim`：语义同上，`ui.py` 继续使用 `Agent`。
  - `simulation/arena/baselines.py`：所有基线加 `uses_truth = True`；它们使用的真值可行判断改名为 `simulation.arena.pilot.truth_valid(sim, team, m)`（原 `valid`，不带 `view` 参数），并为三个新动作返回与真值一致的结果。基线本身不主动丢弃 / 还料。
  - `Sim` 删除 `views`、`macro`、`last_macro` 字段和对 `Perception` 的调用；`Pilot` 不再写这些字段，动作状态只保存在 `Pilot.status` 中。

- [ ] **Step 1: 写失败测试（核心场景即设计文档 5.3 的 4 号塔例子）**

```python
def test_premise_failure_triggers_redecision_with_aborted_status():
    seen = []

    def policy(ws):
        seen.append(ws)
        if len(seen) == 1:
            return Decision(PLACE_BLOCK + 4, GAZE_SITE + 4)
        return Decision(WAIT, GAZE_AUTO)

    m = Match(seed=0)
    setup_holding_block_believing_tower4_has_base(m)   # 本方手持地块；WorldModel 里 4 号为 1 个红塔基
    m.sim.towers[4] = Tower([RED, BLUE])               # 真值：对手已放中段
    drive(m, {RED: policy}, until=lambda: len(seen) >= 2)
    ws = seen[1]
    assert ws.me.last.macro == PLACE_BLOCK + 4 and ws.me.last.status == "aborted"
    assert ws.towers[4].probs[tower_state_index((RED, BLUE), None)] == 1
    assert ws.me.holding.blocks[1] == 1                  # 块还在手里，策略据此重新选择

def test_same_macro_on_period_does_not_restart():
    ...  # 每次都返回同一 Decision：pilot.t0 不变，期间 pending() 每 decision_period 触发一次

def test_period_trigger_every_second():
    ...  # 一个 20 s 的 WAIT 之外的长动作期间，策略被调用的间隔 ≈ 1.0 s（±dt）

def test_baselines_still_play_full_matches():
    # 移植旧 test_baselines_play_full_matches：各基线两两对打，分数 > 200、手持数不超限

def test_simultaneous_decisions_do_not_see_each_other():
    # 移植旧同名测试：同一 tick 决策的双方，看不到对方刚选的动作
```

`setup_holding_block_believing_tower4_has_base`、`drive` 为测试内助手：前者直接设置机器人站位、手持物，并向 `m` 的红方 `WorldModel` 注入一帧 t=当前时刻、只含 4 号塔为红塔基的 `FrameDetections`（相机背对 4 号，确保下一帧看不到）；后者循环 `run()` / `pending()` / `assign()`，未在字典里的队伍用 `make("l2")`。

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/simulation/test_match.py -v`
Expected: FAIL

- [ ] **Step 3: 实现，并删除 `perception.py`**

`tests/simulation/test_arena.py` 中依赖 `sim.views` 或 `valid(..., view)` 的测试改用 `truth_valid` 或删除（视线相关测试已在任务 7 移植）。

- [ ] **Step 4: 运行全部 simulation 测试**

Run: `pytest tests/simulation tests/common tests/sense -q`
Expected: 全部 PASS（`tests/strategy` 中依赖旧观测的测试在任务 11 修复，本步不跑）

- [ ] **Step 5: Commit**

```bash
git add -A simulation tests/simulation
git commit -m "feat(simulation): 决策改为随时触发，删除旧 Perception"
```

### Task 11: 观测编码 v5、双输出头网络、训练与入口脚本、边界测试

**Files:**
- Modify: `strategy/obs.py`、`strategy/model.py`、`train.py`、`evaluate.py`、`play.py`、`simulation/ui.py`
- Create: `tests/test_boundaries.py`
- Modify tests: `tests/strategy/test_obs.py`、`tests/strategy/test_model.py`、`tests/simulation/test_ui.py`

**Interfaces:**
- Consumes: `WorldState`（任务 3）、`actions`（任务 5）、`mask`（任务 6）、`Match` / `play` / 策略协议（任务 10）
- Produces:
  - `strategy/obs.py`：`OBS_VERSION = 5`、`OBS_DIM`、`encode(ws: WorldState, cfg) -> np.ndarray[float32]`、`encode_mask(ws, cfg) -> np.ndarray[bool]`（长度 38，网络视角编号）。编码内容：剩余时间；本机（位置、平台、手持物概率、性能、云台方位的 sin/cos、当前注视目标 one-hot、当前与上一个动作的类别 + 目标 one-hot 及状态 one-hot（running/ok/failed/aborted）、距开始的时间）；本方补给；对手（可见、距上次看到的时间、位置、速度、平台、手持物、性能及置信度、意图分布）；每座塔的 15 个状态概率（换成"本方 / 对方"颜色）+ 距上次看到的时间；基座（无 / 本方 / 对方）；比分估计。全部按"本方在西半场"镜像。布局由实现者决定，以常量切片暴露在模块内供测试使用。
  - `strategy/model.py`：`Net(hidden=256)` 增加 `gaze` 头（`Linear(hidden, N_GAZES)`，初始化增益 0.01）；`forward(obs, mask, h=None) -> (macro_logits, gaze_logits, value, h)`；`arch()` 增加 `"n_gazes"`。`NetPolicy(net, greedy=True, cfg=None)`，`__call__(ws: WorldState) -> Decision`（隐状态按 `(id(对局), team)` 区分，新对局自动清零：用 `ws.t` 回到更小值判断）。`load_policy(path, greedy=True)` 不变。
  - `train.py`：轨迹每步记录 `(obs, mask, macro, gaze, logp_macro + logp_gaze, value, reward, t)`；PPO 的比率用两头对数概率之和；熵为两头之和。`collect` 用新的 `Match` 接口：`m.pending()` → `m.world_state(t)` → 网络 → `m.assign(t, Decision(...))`；规则基线（`uses_truth`）仍用 `policy(m.sim, t)`。
  - `evaluate.py`、`play.py`、`simulation/ui.py`：改用新的 `play` / `Agent`；`ui.py` 的"AI 意图"面板显示当前高层动作名与注视目标名。
  - `tests/test_boundaries.py`：用 `ast` 解析 `common/`、`sense/`、`strategy/` 下所有 `.py` 的 import，按 Global Constraints 的依赖表判定。

- [ ] **Step 1: 写 / 改测试**

```python
# tests/test_boundaries.py
ALLOWED = {"common": {"common"}, "sense": {"common", "sense"}, "strategy": {"common", "strategy"}}
PROJECT = {"common", "sense", "strategy", "simulation"}

def test_package_boundaries():
    for pkg, allowed in ALLOWED.items():
        for path in (ROOT / pkg).rglob("*.py"):
            for top in imported_top_levels(path):   # ast 遍历 Import / ImportFrom（相对 import 视为本包）
                if top in PROJECT:
                    assert top in allowed, f"{path} imports {top}"
```

`tests/strategy/test_obs.py` 改写为基于 `WorldState` 的测试，至少包含：
- `test_mirror_matches_geometry`（保留）；
- `test_both_teams_see_a_mirrored_game_identically`：用 `Match` 打镜像对局（双方同一个确定性 `WorldState` 策略，例如"能放就放、否则拿料、否则等待"），每次决策时双方 `encode` 结果相同、掩码相同；
- `test_tower_probs_are_relative_to_own_colour`：红方看到红塔基与蓝方看到蓝塔基，编码相同；
- `test_aborted_status_is_encoded`：`ws.me.last.status == "aborted"` 时对应 one-hot 为 1；
- `test_encode_has_fixed_size`：`encode(...).shape == (OBS_DIM,)`。

`tests/strategy/test_model.py` 中各测试按双头接口更新：`test_initial_policy_is_near_uniform_over_legal_actions` 对两个头分别检查；`test_checkpoint_records_architecture` 断言 `arch["obs_version"] == 5` 且含 `"n_gazes": 17`；`test_collect_and_update_run`、`test_evaluate_against_baseline_and_model` 保持原意。

- [ ] **Step 2: 运行，确认失败**

Run: `pytest tests/strategy tests/test_boundaries.py -v`
Expected: FAIL

- [ ] **Step 3: 实现**

- [ ] **Step 4: 运行全部测试**

Run: `pytest -q`
Expected: 全部 PASS

- [ ] **Step 5: 训练与对战冒烟**

Run: `conda run -n WTR-27 python train.py --hours 0.02 --run /tmp/claude-ws-smoke`，以及 `conda run -n WTR-27 python evaluate.py /tmp/claude-ws-smoke/best.pt --games 4`
Expected: 训练正常结束并写出检查点；评估打印胜负统计（数值不作要求）

- [ ] **Step 6: 记录训练吞吐量**

在同一台机器上，分别在阶段 0 完成时的提交（任务 2）和本任务完成后，运行 `conda run -n WTR-27 python train.py --hours 0.05 --run /tmp/claude-bench-<x>`，记录 TensorBoard 或日志中的每秒决策数 / 每秒 tick 数，把两组数字写进 README 的"训练与评估"一节，注明阶段 1 的决策周期为 1.0 s。

- [ ] **Step 7: 更新 README 并 Commit**

README 说明：观测版本 5、动作 38 个、注视目标 17 个、决策时机、旧检查点需重新训练、`--frontend` 将在阶段 4 提供。

```bash
git add -A strategy train.py evaluate.py play.py simulation/ui.py tests README.md
git commit -m "feat(strategy): 观测与网络改为只读 WorldState，加入云台输出头"
```
