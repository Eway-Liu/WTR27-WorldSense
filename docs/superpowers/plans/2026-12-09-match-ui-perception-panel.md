# 感知面板 + 两车卡位修复 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修掉 Pilot 卡位判断，并在 2D 对战界面旁为神经网络一方加"相机画面 → 检测 → WorldModel → 决策"面板。

**Architecture:** 卡位只改 `Pilot._drive` 的被挡判断。面板由新模块 `simulation/scene/arena_scene.py` 把 `Sim` 真值同步进现有 `Field` 场景、算相机位姿并渲染 / 投影；`Seat` 保存本 tick 检测帧；`ui.py` 只读 `Seat.last_frames`、`Seat.ws` 与场景画面。

**Tech Stack:** Python 3.12、numpy、pygame、pytest（conda 环境 WTR-27：`/Users/eway/anaconda3/envs/WTR-27/bin/python`）。

**Spec:** `docs/superpowers/specs/2026-12-09-match-ui-perception-panel-design.md`

## Global Constraints

- 不加新依赖；`common`、`sense`、`strategy` 不得 import `simulation`（`tests/test_boundaries.py` 检查）。
- 不改训练流程、观测编码、策略网络。
- 面板只给 WorldState 策略一方（`Agent` 且 `policy` 无 `uses_truth`，实际即神经网络）；人工、规则基线不显示，也不为显示新建 `Seat`。
- 面板标题含 `检测来源：代理前端（真值）`；决策行含 `决策来源：WorldModel → 神经网络`。
- 高度换算：arena 以 L1 台面为 0；scene 中 L1 台面 600、L2 台面 900。
- 保留 `simulation/ui.py` 中 `label()` 对 `"fail"` 的处理（未提交的修复，随面板一并提交）。
- 1× 速度、一方神经网络时绘制 ≥ 20 fps。

## Review Focus

- 机器人在执行 `arrive`（入场前）时：相机仍可渲染，不报错（冒烟测试覆盖整局，含开局）。
- 云台看自己（`gimbal_self`）的帧：面板写"看自己：…"，不画塔框（Task 4 测试）。
- 两方都是神经网络：`Tab` 切换后面板换成另一方（Task 4 测试）。
- 没有神经网络一方：窗口宽度与现在一致，不渲染相机（Task 4 测试）。
- 塔投影框全在画面外：不抛异常，在边缘标"画面外"（Task 3 测试）。

---

### Task 1: 卡位判断修复

**Files:**
- Modify: `simulation/arena/pilot.py`（`_drive` 中 `self.stuck = ...` 一行）
- Test: `tests/simulation/test_pilot.py`

- [ ] **Step 1: 写失败测试 `test_head_on_in_l2_corridor_unjams`**：`Sim(seed=0)`，`next_delivery` 设为 inf；红车放 `(level=2, x=-1100, y=427)`，蓝车放 `(level=2, x=-1100, y=-283)`，两车 `action=None`。红 Pilot 设 `Decision(FLIP_TOP + 7, GAZE_AUTO)`，蓝 Pilot 设 `Decision(FLIP_TOP + 2, GAZE_AUTO)`（各用自己的 `WorldState.initial`，并把 `ws.opponent` 的 x/y/level/visible 设成对方真值，使避让可用）。两 Pilot 同时推进 50 tick（5 s），断言至少一车相对起点移动 > 100 mm。
- [ ] **Step 2: 运行确认失败**：`pytest tests/simulation/test_pilot.py::test_head_on_in_l2_corridor_unjams -v` → FAIL（位移 < 1 mm 量级）。
- [ ] **Step 3: 实现**：被挡判断改为"上一 tick 记录存在、同一层、平面位移 < 5 mm"则 `stuck += 1`，否则清零。常量 `STUCK_EPS = 5.0` 放在 pilot.py 顶部。
- [ ] **Step 4: 运行 `pytest tests/simulation -q`** → 全部 PASS。
- [ ] **Step 5: Commit** `fix: Pilot 被挡判断改为按位移阈值，修复两车长时间卡位`

### Task 2: 卡位统计脚本

**Files:**
- Create: `simulation/tools/jam_stats.py`

**Interfaces:**
- Produces: `jams(red, blue, seed) -> list[tuple[float, float]]`（每段 (开始时刻, 时长)），CLI `python -m simulation.tools.jam_stats --red planner --blue <模型路径或基线名> --games 6`，打印每局 ≥ 5 s 的段和总秒数。

- [ ] **Step 1: 实现**：定义见 spec §4.1（同层、中心距 < 2×`robot_radius` + 150、双方 `action is None`、2 s 窗口内各自位移 < 50 mm）。对局用 `simulation.arena.match.Agent`，策略名用 `baselines.make`，路径用 `strategy.model.load_policy`。
- [ ] **Step 2: 验证**：在 Task 1 之前的提交上（`git stash` 不需要：用 `git worktree` 或对比此前记录）不重跑；直接在当前代码上跑 `--red planner --blue planner --games 6` 与 `--red planner --blue <p2 latest.pt> --games 6`，期望：无 ≥ 10 s 段，总秒数分别 ≤ 26 与 ≤ 17（修复前 264 / 170 的 10%）。
- [ ] **Step 3: Commit**（与 Task 1 同一提交亦可）`feat: 卡位统计脚本`

### Task 3: 场景同步与相机渲染

**Files:**
- Create: `simulation/scene/arena_scene.py`
- Test: `tests/simulation/test_arena_scene.py`

**Interfaces:**
- Consumes: `simulation.scene.sim_field`（`Field`、`TowerState`、`Prism`、`ColoredBox`、`Camera`、`TOP_RED/TOP_BLUE`、`TEAM_BLOCK_COLORS`、`L1_TOP_Z`、`L2_TOP_Z`），`simulation.tools.sim_app.camera_scene_faces`，`simulation.scene.camera_frame.render_camera_frame`。
- Produces:
  - `scene_z(level: int) -> float`
  - `camera_of(sim, team) -> Camera`
  - `class ArenaScene`: `__init__()`；`render(sim, team, size=(384, 216)) -> pygame.Surface`；`project_box(sim, team, lo, hi, size) -> pygame.Rect | None`（世界轴对齐盒 8 角投影后的包围矩形，裁剪到画面；全在画面外或在相机后返回 None）；`site_box(site_id) -> (lo, hi)`、`robot_box(sim, team) -> (lo, hi)`、`transfer_box(owner) -> (lo, hi)`、`pedestal_box() -> (lo, hi)`（scene 坐标）。
  - `tower_states(sim) -> dict[int, TowerState]`

- [ ] **Step 1: 写失败测试**：
  - `test_scene_z`：`scene_z(1) == 600`，`scene_z(2) == 900`。
  - `test_camera_follows_robot_and_mirrors`：`Sim(seed=0)`，红车置 (x=-1000, y=2000, level 1)、蓝车置镜像 (x=-1000, y=-2000)，`camera_bearing` 分别为 θ 与 −θ（通过 `sim.robots[t].gimbal` / heading 设定，或直接 monkeypatch `sim.camera_bearing`）；断言相机 x 相等、y 互为相反数、z = 600 + `rig.mount_height`、`yaw_deg` 互为相反数。
  - `test_tower_states_map_blocks_and_top`：某塔 `blocks=[RED, BLUE]`、`top=BLUE` → `TowerState((RED, BLUE), TOP_BLUE)`；空塔 → `TowerState((), None)`。
  - `test_visible_far_towers_project_into_frame`：跑 `SurrogateFrontend.observe` 若干朝向；对每个被判可见且与相机距离 ≥ 1500 mm 的塔，`project_box(...)` 不为 None。
  - `test_offscreen_box_returns_none`：相机背后的盒子 → None。
  - `test_render_returns_surface_of_size`：`render(sim, RED, (384, 216)).get_size() == (384, 216)`。
- [ ] **Step 2: 运行确认失败**（模块不存在）。
- [ ] **Step 3: 实现**：静态面（`camera_scene_faces(field, [])`）缓存；每次 `render` 追加塔方块（`Field(tower_states=...)` 的 `blocks()`）、机器人（16 棱柱，半径 `robot_radius`，高 450，队色 `TEAM_BLOCK_COLORS`；顶上手持物 150 mm 小方块：地块队色、天空块半红半蓝、五色石金色 (218,165,32)）、传递区库存（放在 scene 传递区顶面 z=600，排布同 2D 界面：x = −1050 − (i//3)·260，y = m·3500 − (i%3−1)·280）、基座上的五色石。机器人在 `arrive` 动作中也照常画。相机 `Camera(x, y, height=rig.mount_height, ground_z=scene_z(level), yaw_deg=deg(bearing), pitch_deg=deg(rig.pitch), fov_v_deg=deg(rig.fov_v), aspect=rig.aspect)`。
- [ ] **Step 4: 运行 `pytest tests/simulation/test_arena_scene.py -v`** → PASS。

### Task 4: Seat 保存检测帧 + 面板

**Files:**
- Modify: `simulation/arena/match.py`（`Seat.__init__` 加 `self.last_frames = []`；`sense` 保存本 tick 帧）
- Modify: `simulation/ui.py`
- Test: `tests/simulation/test_ui.py`、`tests/simulation/test_match.py`

**Interfaces:**
- Consumes: Task 3 的 `ArenaScene`。
- Produces: `Seat.last_frames: list[FrameDetections]`；`Game.watch: int | None`（所选网络方队伍号，无则 None）；`Game.panel_lines() -> list[str]`（面板文字，便于测试）；`frame_image(seat, scene, sim, team, size)`。

- [ ] **Step 1: 写失败测试**：
  - `test_seat_keeps_last_frames`（test_match）：跑一个 `Match` 若干 tick，`seat.last_frames` 非空且 `t == sim.t`。
  - `test_panel_only_for_worldstate_policy`：`Game(("nn", NetPolicy(Net(32))), ("l2", make("l2")))` → `watch == RED`，窗口宽 > 1200；`Game(("l2",...),("flipper",...))` → `watch is None`，窗口宽 == 1200，且整局 `draw()` 不调用渲染（monkeypatch `ArenaScene.render` 计数为 0）。
  - `test_tab_switches_between_two_nets`：两方都是 `NetPolicy`，按 `Tab` 后 `watch` 由 RED 变 BLUE。
  - `test_panel_labels`：`panel_lines()` 含 `检测来源：代理前端（真值）` 与 `决策来源：WorldModel → 神经网络`。
  - `test_self_view_frame_text`：伪造 `last_frames = [FrameDetections(..., self_holding=Holding.known(1, False, False))]`，`panel_lines()` 含 `看自己`。
  - `test_full_match_smoke`：dummy 驱动下 `NetPolicy(Net(32))` 对 `planner`，整局每 tick `update(cfg.dt)` + `draw()` 不报错。
- [ ] **Step 2: 运行确认失败。**
- [ ] **Step 3: 实现**：
  - `Seat.sense`：`frames = self.frontend.observe(...)`；`self.last_frames = frames`。
  - `Game`：`watch` = 第一个 WorldState 策略一方；有则 `W = 1200 + 440`。`Tab` 在两方均为 WorldState 策略时切换。
  - 相机画面：按 `sim.t` 每 0.1 s 最多重渲染一次（缓存 Surface，暂停不渲染），`pygame.transform.smoothscale` 到列宽 420×236。
  - 叠加：塔框标签为三层 argmax 类别 + 概率（如 `#4 红/红/红面 1.00`）；基座、传递区、对手同理；`project_box` 为 None 时在画面边缘写 `#n 画面外`。
  - WorldModel 区：10 行塔（最可能状态名用 `common.rules.TOWER_STATES` + 概率，`last_seen` 超过 10 s 灰色）、对手（估计位置、可见 / 上次看到、意图前 3）、`score ± score_std`、补给。决策行沿用 `_target()` 文本。
  - 2D 场地：所选网络方的视场扇形（半透明，长 3 m，角宽 `rig.fov_h`），对手估计位置圈（半径 = sqrt(迹/2) 的位置标准差，下限 150 mm）。
  - `frame_image`：`getattr(seat.frontend, "last_image", None)` 有则用之，否则 `scene.render`。
- [ ] **Step 4: 运行 `pytest -q`** → 全部 PASS；冒烟实测 1× 下帧率（打印平均绘制耗时）。
- [ ] **Step 5: 更新 README 对战一节**：面板说明、`Tab`、完整流程示例改为 `python play.py --red planner --blue <模型>`，删去"对战界面目前不画相机视野"一句；卡位统计命令。
- [ ] **Step 6: Commit** `feat: 对战界面加神经网络一方的感知面板（相机画面、检测、WorldModel、决策）`
