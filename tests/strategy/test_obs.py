import numpy as np
import pytest

from simulation.arena.baselines import make
from common.config import PERF_KEYS, Config
from common.field import BLUE, RED, SITES
from simulation.arena.match import Match, play
from strategy.obs import (MACRO_DIM, MIRROR, N_KINDS, OBS_DIM, PEDESTAL_DIM, ROBOT_DIM, SPEED_SCALE,
                            SUPPLY_DIM, TIME_SCALE, TOWER_DIM, encode, encode_mask, to_real)
from simulation.arena.pilot import Pilot
from strategy.actions import FLIP_TOP, N_MACROS, PICK_BLOCK, PLACE_BLOCK, PLACE_TOP, WAIT
from simulation.arena.sim import BLOCK, TOP, Command, Sim, Tower

POSE_CONF = 1 + 2 * ROBOT_DIM
PERF_CONF = slice(POSE_CONF + 1, POSE_CONF + 1 + len(PERF_KEYS))
TOWERS = PERF_CONF.stop
SCORE = TOWERS + len(SITES) * TOWER_DIM + SUPPLY_DIM + PEDESTAL_DIM
LAST = OBS_DIM - MACRO_DIM - 2
OPP = LAST - MACRO_DIM - 2


def ready(cfg=None, perf=(1.0, 1.0)):
    sim = Sim(cfg, seed=0, perf=perf)
    for r in sim.robots:
        r.action = None
    return sim


def test_mirror_matches_geometry():
    for i, j in enumerate(MIRROR):
        a, b = SITES[i], SITES[j]
        assert (a.x, a.y, a.level) == (b.x, -b.y, b.level)
        assert a.owner == (None if b.owner is None else 1 - b.owner)


def test_action_mapping():
    assert [to_real(RED, m) for m in range(N_MACROS)] == list(range(N_MACROS))
    assert sorted(to_real(BLUE, m) for m in range(N_MACROS)) == list(range(N_MACROS))
    assert to_real(BLUE, PLACE_BLOCK + 1) == PLACE_BLOCK + 8


def test_both_teams_see_a_mirrored_game_identically():
    # 同一个确定性策略镜像对战，双方每次决策时看到的观测应完全相同
    m = Match(seed=0)
    pol = make("home")
    seen = {RED: [], BLUE: []}
    while not m.sim.done and m.sim.t < 25:
        todo = [(t, encode(m.sim, t), encode_mask(m.sim, t), pol(m.sim, t)) for t in m.pending()]
        for t, o, k, a in todo:
            seen[t].append((o, k))
            m.assign(t, a)
        m.run()
    assert len(seen[RED]) == len(seen[BLUE]) > 5
    for (o1, k1), (o2, k2) in zip(seen[RED], seen[BLUE]):
        assert o1.shape == (OBS_DIM,)
        np.testing.assert_allclose(o1, o2, atol=1e-6)
        assert (k1 == k2).all()
    assert any(o[LAST:LAST + MACRO_DIM].any() for o, _ in seen[RED])


def test_l2_blocks_l1_opponent_in_front():
    sim = ready()
    sim.step({})
    hidden = encode(sim, RED)
    assert hidden[POSE_CONF] == 0
    assert not hidden[1 + ROBOT_DIM:1 + ROBOT_DIM + 7].any()

    # 北侧通道在 L2 平台之外，双方仍在 L1 时这里可以看到对方。
    for r in sim.robots:
        r.x, r.y = 2200, r.y * 0.8
    sim.step({})
    assert encode(sim, RED)[POSE_CONF] == 1
    sim.step({RED: Command(move=(0, 1))})
    assert encode(sim, RED)[POSE_CONF] == 0
    sim.step({})
    assert encode(sim, RED)[POSE_CONF] == 0  # 停车时保持朝向


def test_hidden_tower_keeps_last_visible_state_without_leaking_into_mask_or_score():
    sim = ready(Config(observation_half_life=0.2))
    red = sim.robots[RED]
    red.x, red.y, red.items = 2550, 900, [BLOCK, TOP]
    site = slice(TOWERS + 4 * TOWER_DIM, TOWERS + 5 * TOWER_DIM)
    sim.towers[4] = Tower([BLUE, RED])
    sim.step({})
    visible = encode(sim, RED)
    assert visible[site].tolist() == [1, 0, 1, 1, 0, 0, 0, 1]
    assert visible[SCORE + 1] == pytest.approx(10 / 500)
    assert encode_mask(sim, RED)[PLACE_TOP + 4]

    sim.step({RED: Command(move=(0, 1))})
    sim.towers[4].top = BLUE
    sim.delivered[BLUE][BLOCK] = 8
    sim.step({})
    hidden = encode(sim, RED)
    np.testing.assert_equal(hidden[site][:-1], visible[site][:-1])
    assert 0 < hidden[site][-1] < visible[site][-1]
    assert hidden[SCORE + 1] == visible[SCORE + 1]
    assert hidden[SCORE + 2] < visible[SCORE + 2]
    assert encode_mask(sim, RED)[PLACE_TOP + 4]
    assert not encode_mask(sim, RED)[FLIP_TOP + 4]

    sim.step({RED: Command(move=(0, -1))})
    seen_again = encode(sim, RED)
    assert seen_again[site][-2:].tolist() == [1, 1]
    assert seen_again[SCORE + 1] == pytest.approx(50 / 500)
    assert not encode_mask(sim, RED)[PLACE_TOP + 4]
    assert not encode(ready(), RED)[site].any()


def test_hidden_target_does_not_end_macro_at_a_distance():
    sim = ready()
    sim.towers[4] = Tower([BLUE, BLUE], BLUE)
    sim.robots[RED].items = [TOP]
    pilot = Pilot(RED)
    pilot.set(sim, PLACE_TOP + 4)
    cmd = pilot.command(sim)
    assert not pilot.idle and cmd.move != (0, 0)


def test_perf_uses_nominal_prior_until_movement_is_observed():
    sim = ready(perf=(1.0, {"robot_speed": 1.2, "flip_time": 0.8}))
    c = sim.cfg
    opp = slice(8 + ROBOT_DIM, 1 + 2 * ROBOT_DIM)
    for r in sim.robots:
        r.x, r.y = 2200, r.y * 0.8
    sim.step({})
    red = encode(sim, RED)
    nominal = [getattr(c, key) / (SPEED_SCALE if key == "robot_speed" else TIME_SCALE)
               for key in PERF_KEYS]
    np.testing.assert_allclose(red[opp], nominal)
    assert not red[PERF_CONF].any()
    assert encode(sim, BLUE)[8] == pytest.approx(1800 / SPEED_SCALE)
    sim.step({BLUE: Command(move=(0, -1))})
    red = encode(sim, RED)
    assert red[opp.start] == pytest.approx(1800 / SPEED_SCALE)
    assert 0 < red[PERF_CONF.start] < 1
    assert not red[PERF_CONF][1:].any()


@pytest.mark.parametrize("observed_to_end", [True, False])
def test_action_duration_requires_a_complete_sighting(observed_to_end):
    sim = ready(perf=(1.0, {"place_base_time": 2.0}))
    r, o = sim.robots
    r.level, r.x, r.y = 2, 650, 600
    o.level, o.x, o.y, o.items = 2, 1100, -650, [BLOCK]
    sim.step({})
    sim.step({BLUE: Command(action=("place", 6))})
    if not observed_to_end:
        r.heading = (0, 1)
        sim.step({})
        r.heading = (0, -1)
    while o.action:
        sim.step({})
    idx = PERF_KEYS.index("place_base_time")
    red = encode(sim, RED)
    assert red[8 + ROBOT_DIM + idx] == pytest.approx((1 if observed_to_end else 2) / TIME_SCALE)
    assert bool(red[PERF_CONF][idx]) == observed_to_end


def test_intent_uses_visible_interaction_and_mirrors_target():
    sim = ready()
    r, o = sim.robots
    r.level, r.x, r.y = 2, 650, 600
    o.level, o.x, o.y = 2, 1100, -650
    o.items = [BLOCK]
    sim.macro[BLUE] = (FLIP_TOP + 7, sim.t)
    sim.step({})
    assert not encode(sim, RED)[OPP:LAST].any()

    sim.step({BLUE: Command(action=("place", 6))})
    red = encode(sim, RED)
    assert red[OPP + PLACE_BLOCK] == 1
    assert red[OPP + N_KINDS + 6] == 1
    assert 0 < red[LAST - 1] < 1

    # 蓝方看到红方在真实 3 号建塔处放置，映射为策略坐标的 6 号。
    r.x, r.y, r.items = 1100, 650, [BLOCK]
    sim.step({RED: Command(action=("place", 3))})
    blue = encode(sim, BLUE)
    assert blue[OPP + PLACE_BLOCK] == 1
    assert blue[OPP + N_KINDS + 6] == 1
    sim.step({RED: Command(move=(0, 1))})  # 正在操作时不会移动或转向
    assert encode(sim, RED)[LAST - 1] > 0
    r.heading = (0, 1)
    sim.step({})
    assert not encode(sim, RED)[OPP:LAST].any()


def test_own_last_macro_and_result_are_observed():
    m = Match(seed=0)
    m.run()
    m.assign(RED, WAIT)
    m.assign(BLUE, PLACE_TOP + 4)  # 手里没有塔顶，立刻失败
    m.run()
    assert m.pending() == [BLUE]
    blue = encode(m.sim, BLUE)
    assert blue[LAST + PLACE_BLOCK + 1] == 1 and blue[LAST + N_KINDS + 4] == 1
    assert blue[LAST + MACRO_DIM] == 0                     # 失败
    assert not encode(m.sim, RED)[OPP:OPP + MACRO_DIM].any()  # 蓝方此刻没有在执行的动作
    m.assign(BLUE, WAIT)
    m.run()
    red = encode(m.sim, RED)
    assert red[LAST + WAIT] == 1 and red[LAST + MACRO_DIM] == 1
    assert red[LAST + MACRO_DIM + 1] == pytest.approx(1.0 / 20, abs=0.006)


def test_simultaneous_decisions_do_not_see_each_other():
    seen = []

    def spy(sim, team):
        seen.append((sim.t, team, sim.macro[1 - team]))
        return PICK_BLOCK if sim.transfer[team]["block"] else WAIT

    play([spy, spy], seed=0)
    first = [s for s in seen if s[0] == seen[0][0]]
    assert len(first) == 2 and all(s[2] is None for s in first)
