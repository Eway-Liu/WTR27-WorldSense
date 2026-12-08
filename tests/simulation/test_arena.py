import math
import random

import pytest

from simulation.arena.baselines import make
from common.config import PERF_KEYS, Config, perf_factors, random_perf
from common.field import BLUE, RED, SITES, START, legal
from common.worldstate import WorldState
from simulation.arena.pilot import (Pilot, FLIP_TOP, N_MACROS, PICK_TOP, PLACE_BLOCK, PLACE_TOP, stands,
                                    truth_valid)
from simulation.arena.sim import BLOCK, TOP, Command, Sim, Tower
from strategy.actions import Decision


def ready(team=RED, items=(), near=None, level=1):
    """机器人已到场、手持 items、站在建塔处 near 的操作位上的仿真。TR 不投放。"""
    sim = Sim(seed=0)
    sim.next_delivery = [math.inf, math.inf]
    for r in sim.robots:
        r.action = None
    r = sim.robots[team]
    r.items = list(items)
    if near is not None:
        lv, x, y = next(s for s in stands(sim, team, ("place", near)) if s[0] == level)
        r.level, r.x, r.y = lv, x, y
    return sim


def face(sim, team, a):
    """把车头直接转向动作目标（测试里跳过转向过程）。"""
    p, r = sim.action_point(team, a), sim.robots[team]
    if p is not None:
        d = math.hypot(p[0] - r.x, p[1] - r.y)
        r.heading = ((p[0] - r.x) / d, (p[1] - r.y) / d)


def do(sim, team, a):
    face(sim, team, a)
    assert sim.start(team, a)
    while sim.robots[team].action is not None:
        sim.step({})
    return sim.events[-1][3]


def test_site_layout():
    assert len(SITES) == 10
    assert sum(s.owner == RED for s in SITES) == sum(s.owner == BLUE for s in SITES) == 2
    assert sum(s.owner is None and s.level == 1 for s in SITES) == 2
    assert sum(s.level == 2 for s in SITES) == 4


def test_robot_stays_in_own_half_of_l1():
    assert legal(RED, 1, 0.0, 2200, 350)
    assert not legal(RED, 1, 0.0, -2200, 350)
    assert legal(RED, 2, 0.0, -800, 350)  # L2 全公共


def test_every_usable_site_has_a_stand():
    sim = Sim()
    for team in (RED, BLUE):
        for s in SITES:
            if s.owner != 1 - team:
                assert any(lv == s.level for lv, _, _ in stands(sim, team, ("top", s.id)))


def test_build_order_and_scores():
    sim = ready(items=[BLOCK, TOP], near=1)
    assert not sim.can(RED, ("top", 1))  # 塔顶不能直接放在空地或塔基上
    assert do(sim, RED, ("place", 1))
    assert not sim.can(RED, ("top", 1))
    sim.robots[RED].items.append(BLOCK)
    assert do(sim, RED, ("place", 1))
    assert do(sim, RED, ("top", 1))
    assert sim.scores() == [10 + 20 + 40, 0]
    sim.robots[RED].items.append(BLOCK)
    assert not sim.can(RED, ("place", 1))  # 全塔上不能再加


def test_l2_scores_double():
    sim = ready(items=[BLOCK], near=3, level=2)
    assert do(sim, RED, ("place", 3))
    assert sim.scores() == [20, 0]


def test_block_can_be_placed_into_l2_from_l1_but_top_cannot():
    sim = ready(items=[BLOCK, TOP], near=3, level=1)
    sim.towers[3].blocks = [RED]
    assert do(sim, RED, ("place", 3))
    assert not sim.can(RED, ("top", 3))


def test_cannot_use_opponent_exclusive_site():
    sim = ready(items=[BLOCK])
    assert not any(truth_valid(sim, RED, PLACE_BLOCK + s.id) for s in SITES if s.owner == BLUE)


def test_shared_tower_scores_by_colour_and_top_face():
    sim = ready(BLUE, items=[BLOCK, TOP], near=3, level=2)
    sim.towers[3].blocks = [RED]
    assert do(sim, BLUE, ("place", 3))
    assert do(sim, BLUE, ("top", 3))
    assert sim.scores() == [20, 40 + 80]


def test_flip_steals_top():
    sim = ready(BLUE, near=3, level=2)
    sim.towers[3] = Tower([RED, RED], RED)
    assert not sim.can(RED, ("flip", 3))  # 不能翻自己的
    assert do(sim, BLUE, ("flip", 3))
    assert sim.scores() == [60, 80]


def test_flip_needs_a_free_hand():
    sim = ready(BLUE, items=[BLOCK, BLOCK], near=3, level=2)
    sim.towers[3] = Tower([RED, RED], RED)
    assert not sim.can(BLUE, ("flip", 3))


def test_losing_a_race_keeps_the_item():
    sim = ready(RED, items=[BLOCK], near=3, level=2)
    sim.towers[3].blocks = [RED]
    face(sim, RED, ("place", 3))
    assert sim.start(RED, ("place", 3))
    sim.towers[3].blocks.append(BLUE)  # 对手抢先放了中段
    while sim.robots[RED].action is not None:
        sim.step({})
    assert sim.events[-1][3] is False
    assert sim.robots[RED].items == [BLOCK]


def test_protection_needs_two_towers_one_public():
    sim = ready(near=1)
    sim.towers[1] = Tower([RED, RED], RED)
    sim.towers[0] = Tower([RED, RED], RED)
    sim._check_protection()
    assert not sim.unlocked[RED]  # 两座都在专属区
    sim.towers[4] = Tower([RED, RED], RED)
    sim._check_protection()
    assert sim.unlocked[RED] and not sim.unlocked[BLUE]


def test_protection_is_permanent_and_stone_scores_once():
    sim = ready()
    sim.towers[1] = Tower([RED, RED], RED)
    sim.towers[3] = Tower([RED, RED], RED)
    sim._check_protection()
    sim.towers[3].top = BLUE
    sim._check_protection()
    assert sim.unlocked[RED]
    while not sim.stone_ready[RED]:
        sim.step({})
    assert sim.t == pytest.approx(sim.cfg.stone_fetch_time, abs=0.11)

    r = sim.robots[RED]
    r.stone, r.level, r.x, r.y = True, 2, 0.0, 600
    sim.robots[BLUE].stone = True
    assert do(sim, RED, ("stone",))
    assert sim.pedestal == RED and not sim.robots[BLUE].stone
    assert sim.scores()[RED] - sim.scores()[BLUE] >= 250 - 80


def test_stone_cannot_be_carried_with_items():
    sim = ready(items=[BLOCK])
    sim.stone_ready[RED] = True
    r = sim.robots[RED]
    r.x, r.y = stands(sim, RED, ("pick_stone",))[0][1:]
    assert not sim.can(RED, ("pick_stone",))
    r.items = []
    assert do(sim, RED, ("pick_stone",))
    assert not sim.can(RED, ("pick", BLOCK))


def test_tr_schedule():
    cfg = Config()
    sim = Sim(cfg, seed=0)
    while sim.t < cfg.tr_first_delivery + cfg.tr_period + 0.5:
        sim.step({})
    assert sim.transfer[RED] == {BLOCK: 3, TOP: 1}  # (2,0) 然后 (1,1)
    assert sim.scores() == [20, 20]                 # 每个 5 分搬运分
    while not sim.done:
        sim.step({})
    assert sum(sim.transfer[RED].values()) <= cfg.transfer_capacity


def test_perf_scales_speed_and_action_time():
    sim = ready(BLUE, [BLOCK], near=8)
    sim.perf = (perf_factors(1.0), perf_factors(1.25))
    assert sim.duration(BLUE, ("place", 8)) == pytest.approx(sim.cfg.place_base_time / 1.25)
    assert sim.duration(RED, ("climb",)) == sim.cfg.climb_time
    for team in (RED, BLUE):
        r = sim.robots[team]
        r.level, r.x, r.y = 1, -2000, (-2000 if team else 2000)
        x0 = r.x
        sim.step({team: Command(move=(1, 0))})
        assert r.x - x0 == pytest.approx(sim.cfg.robot_speed * sim.cfg.dt * (1.25 if team else 1.0))


def test_perf_parameters_are_independent():
    sim = Sim(seed=0, perf=(1.0, {"robot_speed": 1.2, "flip_time": 0.8}))
    c = sim.cfg
    assert sim.speed(BLUE) == pytest.approx(c.robot_speed * 1.2)
    assert sim.duration(BLUE, ("flip", 3)) == pytest.approx(c.flip_time / 0.8)
    assert sim.duration(BLUE, ("climb",)) == c.climb_time  # 没写的参数不变
    assert sim.speed(RED) == c.robot_speed
    f = random_perf(random.Random(0), 0.3)
    assert set(f) == set(PERF_KEYS) and len(set(f.values())) == len(PERF_KEYS)
    assert all(0.7 <= v <= 1.3 for v in f.values())


def test_planner_only_starts_what_it_can_finish():
    sim = ready(RED, [BLOCK], near=1)
    sim.tick = int((sim.cfg.match_time - 1.0) / sim.cfg.dt)
    assert make("planner")(sim, RED) == 0  # 1 秒放不完塔基 -> WAIT
    sim.tick = int((sim.cfg.match_time - 2.5) / sim.cfg.dt)  # 只够放眼前这座，来不及去分更高的 L2
    assert make("planner")(sim, RED) == PLACE_BLOCK + 1


def test_robots_block_each_other():
    sim = ready()
    a, b = sim.robots
    a.level = b.level = 2
    a.x, a.y, b.x, b.y = 800, 500, 800, -500
    for _ in range(30):
        sim.step({RED: Command(move=(0, -1))})
    assert math.hypot(a.x - b.x, a.y - b.y) >= 2 * sim.cfg.robot_radius - 1e-6


def test_carry_limit_and_truth_valid():
    sim = ready(items=[BLOCK, BLOCK])
    sim.transfer[RED] = {BLOCK: 2, TOP: 1}
    m = [truth_valid(sim, RED, a) for a in range(N_MACROS)]
    assert m[0]
    assert not m[PICK_TOP]
    assert m[PLACE_BLOCK + 1] and not m[PLACE_TOP + 1] and not m[FLIP_TOP + 3]


def test_human_controls(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from simulation.ui import Game

    g = Game("human", ("l2", make("l2")), seed=1)
    sim, me = g.sim, g.sim.robots[RED]

    def press(key):
        g.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
        g.handle(pygame.event.Event(pygame.KEYUP, key=key))
        g.update(0.1)
        while me.action is not None or g.ctrl[RED].queued is not None:   # 先自动转向，再执行
            g.update(0.1)

    def hold(key, seconds):
        g.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
        g.update(seconds)
        g.handle(pygame.event.Event(pygame.KEYUP, key=key))

    g.update(8.0)                      # 入场并等第一批地块
    press(pygame.K_e)
    press(pygame.K_e)
    assert me.items == [BLOCK, BLOCK]
    hold(pygame.K_s, 0.6)              # 往南走到 1 号建塔处旁
    press(pygame.K_e)
    press(pygame.K_e)
    assert sim.towers[0].blocks == [RED, RED] and me.items == []
    g.draw()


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
    face(sim, RED, ("return", BLOCK))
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
    face(sim, RED, ("place", 4))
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


def test_gimbal_self_flag():
    sim = ready()
    r = sim.robots[RED]
    for _ in range(12):
        sim.step({RED: Command(gimbal_self=True)})
    assert r.gimbal_self
    sim.step({RED: Command(gimbal=0.0)})
    assert not r.gimbal_self


def _run_pilot(sim, team, m):
    p = Pilot(team, seed=0)
    p.set(sim, Decision(m))
    ws = WorldState.initial(team, sim.cfg, *START[team], 0.0)
    for _ in range(int(30 / sim.cfg.dt)):
        if p.idle:
            break
        sim.step({team: p.command(sim, ws)})
    assert p.idle
    return p.result


def test_pilot_discards_in_place_and_returns_at_transfer():
    from strategy.actions import DISCARD_BLOCK, RETURN_TOP
    sim = ready(items=[BLOCK])
    r = sim.robots[RED]
    pos = (r.x, r.y)
    assert _run_pilot(sim, RED, DISCARD_BLOCK) and (r.x, r.y) == pos and r.items == []
    sim = ready(items=[TOP])
    assert _run_pilot(sim, RED, RETURN_TOP)
    assert sim.transfer[RED][TOP] == 1 and sim.robots[RED].items == []


def test_heading_turns_at_limited_speed_and_gates_actions():
    sim = ready(items=[BLOCK], near=1)
    r = sim.robots[RED]
    p = sim.action_point(RED, ("place", 1))
    want = math.atan2(p[1] - r.y, p[0] - r.x)
    r.heading = (math.cos(want + math.pi / 2), math.sin(want + math.pi / 2))   # 侧对目标
    assert sim.in_place(RED, ("place", 1)) and not sim.positioned(RED, ("place", 1))
    assert not sim.start(RED, ("place", 1))
    sim.step({RED: Command(face=want)})
    yaw = math.atan2(r.heading[1], r.heading[0])
    turned = abs((yaw - want - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi)
    assert turned == pytest.approx(sim.cfg.turn_speed * sim.cfg.dt)
    for _ in range(10):
        sim.step({RED: Command(face=want)})
    assert sim.positioned(RED, ("place", 1))


def test_heading_independent_of_motion():
    sim = ready()
    r = sim.robots[RED]
    r.heading = (1.0, 0.0)
    x0 = r.x
    sim.step({RED: Command(move=(-1.0, 0.0), face=0.0)})   # 向南平移，车头保持朝北
    assert r.x < x0 and r.heading == pytest.approx((1.0, 0.0))
    sim.step({RED: Command(move=(0.0, -1.0))})            # 不给航向：朝移动方向转
    assert math.atan2(r.heading[1], r.heading[0]) == pytest.approx(-sim.cfg.turn_speed * sim.cfg.dt)


def test_return_time_scales_with_perf():
    sim = Sim(perf=({"return_time": 2.0}, 1.0))
    assert sim.duration(RED, ("return", BLOCK)) == pytest.approx(sim.cfg.return_time / 2)
    assert sim.duration(BLUE, ("return", BLOCK)) == pytest.approx(sim.cfg.return_time)
