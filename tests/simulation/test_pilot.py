import math

from common.config import Config
from common.field import BLUE, PEDESTAL, RED, SITES, START, TRANSFER, team_side
from common.worldstate import WorldState
from sense.rig import CameraRig
from simulation.arena.gimbal import aim
from simulation.arena.pilot import MACRO_TIMEOUT, PLACE_BLOCK, Pilot
from simulation.arena.sim import BLOCK, Command, Sim, Tower
from strategy.actions import (GAZE_AUTO, GAZE_OPP_TRANSFER, GAZE_OPPONENT, GAZE_OWN_TRANSFER, GAZE_PEDESTAL,
                              GAZE_SCAN, GAZE_SELF, GAZE_SITE, WAIT, Decision)

START_POSE = (*START[RED], math.pi / 2)


def make(rig=None):
    sim = Sim(seed=0, rig=rig)
    sim.next_delivery = [math.inf, math.inf]
    for r in sim.robots:
        r.action = None
    ws = WorldState.initial(RED, Config(), *START_POSE)
    return sim, ws, Pilot(RED, seed=0)


def tick(sim, pilot, ws):
    sim.step({RED: pilot.command(sim, ws)})


def bearing(sim, p):
    r = sim.robots[RED]
    return math.atan2(p[1] - r.y, p[0] - r.x)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def test_same_macro_keeps_route_and_clock():
    sim, ws, pilot = make()
    sim.robots[RED].items = [BLOCK]
    assert pilot.set(sim, Decision(PLACE_BLOCK + 4)) is True
    for _ in range(5):
        tick(sim, pilot, ws)
    route, t0 = pilot.route, pilot.t0
    assert route
    assert pilot.set(sim, Decision(PLACE_BLOCK + 4, GAZE_SITE + 4)) is False
    assert pilot.route is route and pilot.t0 == t0
    assert pilot.status.current.gaze == GAZE_SITE + 4
    assert pilot.set(sim, Decision(WAIT)) is True
    assert pilot.status.last.status == "switched"


def test_finished_macro_restarts_fresh():
    sim, ws, pilot = make()
    pilot.set(sim, Decision(WAIT))
    while not pilot.idle:
        tick(sim, pilot, ws)
    assert pilot.status.current is None and pilot.status.last.status == "ok"
    assert pilot.set(sim, Decision(WAIT)) is True


def test_abort_marks_aborted():
    sim, ws, pilot = make()
    pilot.set(sim, Decision(WAIT))
    pilot.abort(sim)
    assert pilot.idle and pilot.status.current is None
    assert pilot.status.last.status == "aborted" and pilot.status.last.ended == sim.t


def test_pilot_does_not_read_truth_to_end_macro():
    sim, ws, pilot = make()
    sim.robots[RED].items = [BLOCK]
    sim.towers[4] = Tower(blocks=[0, 1], top=1)  # 真值已满，ws 认为可放
    pilot.set(sim, Decision(PLACE_BLOCK + 4))
    for _ in range(int(MACRO_TIMEOUT / sim.cfg.dt) + 5):
        tick(sim, pilot, ws)
        if pilot.idle:
            break
    assert pilot.idle and pilot.result is False
    assert sim.events and sim.events[-1][2] == ("place", 4) and sim.events[-1][3] is False
    # 真的走到了塔边才尝试，而不是在原地提前结束
    assert sim._near(sim.robots[RED], (SITES[4].x, SITES[4].y))
    assert pilot.status.last.status == "failed"


def test_opponent_avoidance_uses_ws_only():
    sim, ws, pilot = make()
    ws.opponent.visible, ws.opponent.x, ws.opponent.y, ws.opponent.level = True, 0.0, 0.0, 1
    assert pilot._opponent(ws) == (0.0, 0.0, 1)
    ws.opponent.visible, ws.opponent.last_seen, ws.t = False, 1.0, 5.0
    assert pilot._opponent(ws) is None
    ws.t = 3.5
    assert pilot._opponent(ws) == (0.0, 0.0, 1)


def test_gaze_site_points_camera_at_site():
    sim, ws, pilot = make()
    got, selfv = aim(sim, RED, ws, GAZE_SITE + 4, pilot)
    assert selfv is False
    assert math.isclose(got, bearing(sim, (SITES[4].x, SITES[4].y)))


def test_gaze_fixed_targets():
    sim, ws, pilot = make()
    assert math.isclose(aim(sim, RED, ws, GAZE_PEDESTAL, pilot)[0], bearing(sim, PEDESTAL))
    assert math.isclose(aim(sim, RED, ws, GAZE_OWN_TRANSFER, pilot)[0], bearing(sim, TRANSFER[RED]))
    assert math.isclose(aim(sim, RED, ws, GAZE_OPP_TRANSFER, pilot)[0], bearing(sim, TRANSFER[1 - RED]))


def test_gaze_opponent_unknown_keeps_heading():
    sim, ws, pilot = make()
    assert aim(sim, RED, ws, GAZE_OPPONENT, pilot) == (None, False)


def test_gaze_opponent_known_points_at_estimate():
    sim, ws, pilot = make()
    ws.opponent.x, ws.opponent.y, ws.opponent.last_seen = 500.0, -300.0, 1.0
    assert math.isclose(aim(sim, RED, ws, GAZE_OPPONENT, pilot)[0], bearing(sim, (500.0, -300.0)))


def test_gaze_self_requests_self_view():
    sim, ws, pilot = make()
    assert aim(sim, RED, ws, GAZE_SELF, pilot) == (None, True)


def test_gaze_auto_follows_route_then_target():
    sim, ws, pilot = make()
    assert aim(sim, RED, ws, GAZE_AUTO, pilot) == (None, False)
    sim.robots[RED].items = [BLOCK]
    pilot.set(sim, Decision(PLACE_BLOCK + 4))
    tick(sim, pilot, ws)
    _, _, x, y = pilot.route[0]
    assert math.isclose(aim(sim, RED, ws, GAZE_AUTO, pilot)[0], bearing(sim, (x, y)))


def test_gaze_auto_faces_target_at_stand_and_during_action():
    sim, ws, pilot = make()
    sim.robots[RED].items = [BLOCK]
    target = (SITES[0].x, SITES[0].y)
    pilot.set(sim, Decision(PLACE_BLOCK + 0))
    for _ in range(400):
        cmd = pilot.command(sim, ws)
        if cmd.action is not None:
            break
        sim.step({RED: cmd})
    assert cmd.action == ("place", 0) and pilot.route is None
    assert math.isclose(cmd.gimbal, bearing(sim, target))
    sim.step({RED: cmd})  # 动作开始执行
    assert sim.robots[RED].action is not None
    cmd = pilot.command(sim, ws)
    assert math.isclose(cmd.gimbal, bearing(sim, target))
    while not pilot.idle:
        sim.step({RED: pilot.command(sim, ws)})
    assert pilot.route is None
    assert aim(sim, RED, ws, GAZE_AUTO, pilot) == (None, False)


def test_switched_status_keeps_old_gaze():
    sim, ws, pilot = make()
    pilot.set(sim, Decision(WAIT, GAZE_SITE + 4))
    pilot.set(sim, Decision(PLACE_BLOCK + 4, GAZE_SELF))
    assert pilot.status.last.status == "switched" and pilot.status.last.gaze == GAZE_SITE + 4
    assert pilot.status.current.gaze == GAZE_SELF


def test_scan_sweeps_within_limits():
    for rig in (CameraRig(), CameraRig(pan_limit=math.radians(100), pan_speed=math.radians(120))):
        sim, ws, pilot = make(rig)
        heading = math.atan2(sim.robots[RED].heading[1], sim.robots[RED].heading[0])
        rel = []
        for _ in range(40):
            rel.append(wrap(aim(sim, RED, ws, GAZE_SCAN, pilot)[0] - heading))
            sim.step({})
        assert all(abs(a) <= rig.pan_limit + 1e-9 for a in rel)
        assert max(rel) >= math.pi / 2 and min(rel) <= -math.pi / 2


def test_command_carries_gimbal():
    sim, ws, pilot = make()
    pilot.set(sim, Decision(WAIT, GAZE_SELF))
    cmd = pilot.command(sim, ws)
    assert cmd.gimbal is None and cmd.gimbal_self is True


def test_scan_reaches_pi_monotonically_without_reversal():
    for team in (RED, BLUE):
        sim, ws, pilot = make(CameraRig())
        heading = math.atan2(sim.robots[team].heading[1], sim.robots[team].heading[0])
        side = team_side(team)
        rel = []
        for _ in range(11):
            rel.append(side * wrap(aim(sim, team, ws, GAZE_SCAN, pilot)[0] - heading))
            sim.step({})
        peak = rel.index(max(rel))
        assert rel[peak] > math.pi - math.pi * sim.cfg.dt - 1e-3 and peak >= 9
        assert all(b >= a - 1e-9 for a, b in zip(rel[:peak + 1], rel[1:peak + 1]))


def test_gaze_self_takes_nearer_side_and_mirrors():
    for team in (RED, BLUE):
        sim, ws, pilot = make(CameraRig())
        side = team_side(team)
        sim.robots[team].gimbal = -0.9 * math.pi * side
        cmd = Command(gimbal_self=True)
        sim.robots[team].gimbal_self = False
        sim._gimbal(sim.robots[team], cmd)
        assert abs(sim.robots[team].gimbal - (-0.9 * math.pi * side - side * math.pi * sim.cfg.dt)) < 1e-9
        for _ in range(3):
            sim._gimbal(sim.robots[team], cmd)
        assert sim.robots[team].gimbal_self
        sim.robots[team].gimbal = 0.0   # 正前方恰好平局：按队伍侧
        sim._gimbal(sim.robots[team], cmd)
        assert sim.robots[team].gimbal * side > 0


def test_pilot_turns_to_target_before_acting():
    from simulation.arena.pilot import stands
    sim, ws, pilot = make()
    r = sim.robots[RED]
    r.items = [BLOCK]
    lv, r.x, r.y = next(s for s in stands(sim, RED, ("place", 4)) if s[0] == 1)
    p = sim.action_point(RED, ("place", 4))
    away = math.atan2(r.y - p[1], r.x - p[0])
    r.heading = (math.cos(away), math.sin(away))       # 背对目标
    pilot.set(sim, Decision(PLACE_BLOCK + 4))
    cmd = pilot.command(sim, ws)
    assert cmd.action is None and cmd.face is not None and cmd.move == (0.0, 0.0)
    for _ in range(20):
        tick(sim, pilot, ws)
        if r.action is not None:
            break
    assert r.action == ("place", 4) and sim.facing(RED, ("place", 4))


def test_head_on_in_l2_corridor_unjams():
    """L2 上基座与建塔处之间的窄通道里迎面相遇：被挡住的车沿墙每 tick 仍会滑动不到 1 mm，
    被挡判断不能因此失效，5 s 内至少一方要开始绕行或让路。"""
    from strategy.actions import FLIP_TOP
    sim = Sim(seed=0)
    sim.next_delivery = [math.inf, math.inf]
    start = {RED: (-1099.0, 427.0), BLUE: (-1099.0, -283.0)}  # 差 1 mm 贴墙：被挡后仍沿墙缓慢滑动
    for t, r in enumerate(sim.robots):
        r.action, r.level = None, 2
        r.x, r.y = start[t]
    pilots, states = {}, {}
    for t, site in ((RED, 7), (BLUE, 2)):
        pilots[t], states[t] = Pilot(t, seed=t), WorldState.initial(t, Config(), *start[t], 0.0)
        pilots[t].set(sim, Decision(FLIP_TOP + site, GAZE_AUTO))
    for _ in range(50):
        sim.step({t: pilots[t].command(sim, states[t]) for t in (RED, BLUE)})
    moved = [math.hypot(r.x - start[t][0], r.y - start[t][1]) for t, r in enumerate(sim.robots)]
    assert max(moved) > 100, moved
