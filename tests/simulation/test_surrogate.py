import math
import random
from types import SimpleNamespace

import pytest

from common.field import BLUE, L2_HALF, PEDESTAL, RED, SITES, TRANSFER, legal
from sense.rig import CameraRig
from simulation.arena.sim import BLOCK, TOP, Sim, Tower
from simulation.frontends.self_info import SelfInfoSource
from simulation.frontends.surrogate import SurrogateFrontend
from simulation.scene.arena_scene import camera_of
from simulation.scene.sim_field import Field, tower_visibility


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
    assert min(obs[4].visible) > 0.5 and obs[4].visible[1] == 1 and obs[4].top.tolist() == [1, 0, 0, 0]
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


def layer_ratios(sim, site, team=RED, rig=None):
    frame = SurrogateFrontend(rig or CameraRig()).observe(sim, team)[0]
    return next((o.visible for o in frame.towers if o.site_id == site), None)


def test_close_tower_is_only_partly_in_frame():
    """平视相机贴近塔时，塔基下沿和塔顶都在画面外；退到 2 m 外整塔入镜。"""
    site = SITES[4]
    sim = ready_at(RED, x=site.x, y=site.y + 650)
    aim(sim, RED, (site.x, site.y))
    base, middle, top = layer_ratios(sim, 4)
    assert 0 < base < 0.75 and 0 < top < 0.75 and middle > max(base, top)
    sim.robots[RED].y = site.y + 2000
    assert layer_ratios(sim, 4) == (1, 1, 1)


def test_unseen_layer_reports_no_class():
    """L1 上贴近 L2 塔时塔顶完全出画：该层可见比例为 0，类别概率均匀，不泄露真值。"""
    site = next(s for s in SITES if s.level == 2 and s.y > 0)
    sim = ready_at(RED, x=site.x, y=L2_HALF + 350)
    sim.towers[site.id] = Tower([RED, BLUE], BLUE)
    aim(sim, RED, (site.x, site.y))
    obs = next(o for o in observe(sim).towers if o.site_id == site.id)
    assert obs.visible[2] == 0 and obs.top.tolist() == [0.25] * 4
    assert obs.visible[0] > 0 and obs.base.tolist() == [0, 1, 0]


def test_platform_hides_only_the_lower_part_of_a_tower():
    """隔着 L2 平台看对面的 L1 塔：塔基被挡住一部分，中段和塔顶不受影响。"""
    sim = ready_at(RED, x=-2700, y=600)
    aim(sim, RED, (SITES[4].x, SITES[4].y))
    base, middle, top = layer_ratios(sim, 4)
    assert base < 1 and middle == top == 1


@pytest.mark.parametrize("rig", [CameraRig(), CameraRig(pitch=math.radians(20)),
                                 CameraRig(mount_height=250, mount_forward=150, mount_left=-100)])
def test_layer_ratios_match_3d_camera(rig):
    """与 3D 相机仿真器逐层核对（同样只考虑平台遮挡）。"""
    rng, field = random.Random(0), Field()   # 默认全为满塔，三层都有采样点
    platform = SimpleNamespace(occluders=(field.l1, field.l2))
    checked = differ = 0
    while checked < 300:
        level = rng.choice((1, 2))
        x, y = rng.uniform(-3000, 3000), rng.uniform(-3000, 3000)
        sim = ready_at(RED, x=x, y=y, level=level)
        if not legal(RED, level, x, y, sim.cfg.robot_radius):
            continue
        sim.rig = rig
        site = rng.choice(SITES)
        aim(sim, RED, (site.x, site.y), angle_offset=rng.uniform(-0.8, 0.8))
        expected = tuple(tower_visibility(camera_of(sim, RED), field.towers[site.id], platform)["by_layer"].values())
        got = layer_ratios(sim, site.id, rig=rig) or (0, 0, 0)
        assert got == pytest.approx(expected, abs=0.3), (x, y, level, site)
        differ += got != pytest.approx(expected, abs=1e-3)
        checked += 1
    assert differ <= 6   # 两边水平视场相差 0.02°、遮挡判定容差不同，只有贴着边界的点会不一致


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
