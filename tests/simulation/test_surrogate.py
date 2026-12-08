import math

from common.field import BLUE, PEDESTAL, RED, SITES, TRANSFER
from sense.rig import CameraRig
from simulation.arena.sim import BLOCK, TOP, Sim, Tower
from simulation.frontends.self_info import SelfInfoSource
from simulation.frontends.surrogate import SurrogateFrontend


def ready_at(team=RED, x=0.0, y=0.0, level=1, items=()):
    sim = Sim(seed=0)
    sim.next_delivery = [math.inf, math.inf]
    for r in sim.robots:
        r.action = None
    r = sim.robots[team]
    r.x, r.y, r.level, r.items = x, y, level, list(items)
    return sim


def aim(sim, team, target=None, angle_offset=0.0):
    """车头朝向 +x，云台转到使 camera_bearing 指向 target（再加偏移）。"""
    r = sim.robots[team]
    r.heading = (1.0, 0.0)
    bearing = math.atan2(target[1] - r.y, target[0] - r.x) if target is not None else 0.0
    r.gimbal = (bearing + angle_offset + math.pi) % (2 * math.pi) - math.pi


def observe(sim, team=RED):
    return SurrogateFrontend(CameraRig()).observe(sim, team)[0]


def test_tower_in_fov_is_seen_and_behind_is_not():
    sim = ready_at(RED, x=2200, y=900, level=1)
    aim(sim, RED, (SITES[4].x, SITES[4].y))
    sim.towers[4] = Tower([BLUE])
    det = observe(sim)
    obs = {o.site_id: o for o in det.towers}
    assert obs[4].base.tolist() == [0, 0, 1] and obs[4].middle.tolist() == [1, 0, 0]
    assert obs[4].visible == (1, 1, 1) and obs[4].top.tolist() == [1, 0, 0, 0]
    aim(sim, RED, angle_offset=math.pi)
    assert 4 not in {o.site_id for o in observe(sim).towers}


def test_narrow_fov_excludes_side_targets():
    sim = ready_at(RED, x=2200, y=900, level=1)
    tx, ty = SITES[4].x, SITES[4].y
    half = CameraRig().fov_h / 2
    assert math.radians(50) > half
    aim(sim, RED, (tx, ty), angle_offset=math.radians(50))
    assert 4 not in {o.site_id for o in observe(sim).towers}
    aim(sim, RED, (tx, ty), angle_offset=half - math.radians(2))
    assert 4 in {o.site_id for o in observe(sim).towers}


def test_l2_blocks_l1_target_behind_it():
    # 红方在 L1，对手在 L2 平台另一侧的 L1 上：被平台挡住
    sim = ready_at(RED, x=-2000, y=0, level=1)
    o = sim.robots[BLUE]
    o.level, o.x, o.y = 1, 2000.0, 0.0
    aim(sim, RED, (o.x, o.y))
    low = SurrogateFrontend(CameraRig(mount_height=200.0))  # 视线低于 L2 平台高度 300 mm
    assert low.observe(sim, RED)[0].movers == []
    assert len(observe(sim).movers) == 1  # 默认 500 mm 的相机高于平台，能越过
    o.x, o.y = -2000.0, 1500.0  # 同一侧、无遮挡
    aim(sim, RED, (o.x, o.y))
    movers = low.observe(sim, RED)[0].movers
    assert len(movers) == 1 and movers[0].level == 1 and movers[0].score == 1.0
    assert movers[0].size == 2 * sim.cfg.robot_radius and movers[0].holding is None


def test_self_view_reports_only_holding():
    sim = ready_at(RED, items=[BLOCK, TOP])
    sim.robots[RED].gimbal_self = True
    det = observe(sim)
    assert det.towers == [] and det.movers == []
    assert det.self_holding.blocks.tolist() == [0, 1, 0] and det.self_holding.top == 1
    assert det.localization is not None


def test_pedestal_and_transfer_one_hot():
    sim = ready_at(RED, x=0, y=1500, level=1)
    sim.pedestal = BLUE
    sim.transfer[RED] = {BLOCK: 2, TOP: 1}
    sim.stone_ready[RED] = True
    aim(sim, RED, PEDESTAL)
    det = observe(sim)
    assert det.pedestal.probs.tolist() == [0, 0, 1]
    # 传递区在近处时可见
    from common.field import TRANSFER
    aim(sim, RED, TRANSFER[RED])
    det = observe(sim)
    tr = {t.owner: t for t in det.transfers}[RED]
    n = sim.cfg.transfer_capacity + 1
    assert len(tr.blocks) == n and tr.blocks[2] == 1.0 and tr.tops[1] == 1.0 and tr.stone == 1.0


def _unit(dx, dy):
    d = math.hypot(dx, dy)
    return dx / d, dy / d


def test_arriving_robot_sees_nothing():
    sim = Sim(seed=0)
    det = observe(sim)
    assert det.towers == [] and det.movers == [] and det.localization is not None


def test_self_info_reports_finished_actions_once():
    sim = ready_at(RED, items=[BLOCK])
    sim.robots[RED].heading = (1.0, 0.0)
    from simulation.arena.pilot import stands
    lv, x, y = next(s for s in stands(sim, RED, ("place", 1)) if s[0] == 1)
    sim.robots[RED].x, sim.robots[RED].y = x, y
    src = SelfInfoSource()
    first = src.make(sim, RED, None, None, 3)
    assert first.odometry is None and first.gaze == 3 and first.finished == []
    s1 = SITES[1]
    sim.robots[RED].heading = _unit(s1.x - x, s1.y - y)
    assert sim.start(RED, ("place", 1))
    while sim.robots[RED].action is not None:
        sim.step({})
    info = src.make(sim, RED, None, None, 0)
    assert [(f.action, f.ok) for f in info.finished] == [(("place", 1), True)]
    assert abs(info.finished[0].t_end - sim.t) <= sim.cfg.dt + 1e-9 and info.finished[0].t_start >= 0 and info.finished[0].t_start < info.finished[0].t_end
    assert info.odometry.t1 == sim.t and abs(info.odometry.dx) < 1e-9
    assert src.make(sim, RED, None, None, 0).finished == []
    assert "robot_speed" in info.perf


def test_odometry_in_body_frame():
    sim = ready_at(RED, x=0, y=1000)
    sim.robots[RED].heading = (0.0, 1.0)  # 朝 +y
    src = SelfInfoSource()
    src.make(sim, RED, None, None, 0)
    sim.robots[RED].y += 10.0
    sim.robots[RED].x -= 4.0              # 车体左侧（朝 +y 时左为 -x）
    sim.tick += 1
    o = src.make(sim, RED, None, None, 0).odometry
    assert abs(o.dx - 10.0) < 1e-9 and abs(o.dy - 4.0) < 1e-9 and abs(o.dyaw) < 1e-9


def test_pick_record_survives_transfer_leaving_view():
    """拿取完成前一帧传递区在视野内，完成后离开视野：库存仍应扣 1（t_end 对齐效果可见的帧）。"""
    from common.config import Config
    from strategy.world_model import WorldModel
    from simulation.arena.pilot import stands
    sim = ready_at(RED)
    sim.transfer[RED][BLOCK] = 2
    sim.robots[RED].heading = (1.0, 0.0)
    lv, x, y = next(iter(stands(sim, RED, ("pick", BLOCK))))
    r = sim.robots[RED]
    r.x, r.y, r.level = x, y, lv
    aim(sim, RED, TRANSFER[RED])
    front, src = SurrogateFrontend(CameraRig()), SelfInfoSource()
    wm = WorldModel(RED, Config(), (r.x, r.y, 0.0))
    det = front.observe(sim, RED)[0]
    assert any(t.owner == RED for t in det.transfers)
    wm.update(det)
    assert wm.state().supply.blocks == 2
    r.heading = _unit(TRANSFER[RED][0] - r.x, TRANSFER[RED][1] - r.y)
    assert sim.start(RED, ("pick", BLOCK))
    while r.action is not None:
        wm.update(front.observe(sim, RED)[0])
        sim.step({})
    assert sim.transfer[RED][BLOCK] == 1
    aim(sim, RED, angle_offset=math.pi)              # 完成后云台转开，传递区离开视野
    det = front.observe(sim, RED)[0]
    assert not any(t.owner == RED for t in det.transfers)
    wm.update(det)
    wm.update_self(src.make(sim, RED, None, None, 0))
    assert wm.state().supply.blocks == 1
