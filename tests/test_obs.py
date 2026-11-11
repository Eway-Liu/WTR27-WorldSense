import numpy as np
import pytest

from worldsense.baselines import make
from worldsense.config import PERF_KEYS
from worldsense.field import BLUE, RED, SITES
from worldsense.match import Match, play
from worldsense.obs import (MACRO_DIM, MIRROR, N_KINDS, OBS_DIM, ROBOT_DIM, SPEED_SCALE, TIME_SCALE,
                            encode, encode_mask, to_real)
from worldsense.pilot import (FLIP_TOP, N_MACROS, PICK_BLOCK, PLACE_BLOCK, PLACE_STONE, PLACE_TOP,
                              WAIT)
from worldsense.sim import Sim

OPP = OBS_DIM - 2 * MACRO_DIM - 3   # 对手意图段的起点
LAST = OPP + MACRO_DIM + 1          # 自己上一个高层动作段的起点


def test_mirror_matches_geometry():
    for i, j in enumerate(MIRROR):
        a, b = SITES[i], SITES[j]
        assert (a.x, a.y, a.level) == (-b.x, b.y, b.level)
        assert a.owner == (None if b.owner is None else 1 - b.owner)


def test_action_mapping():
    assert [to_real(RED, m) for m in range(N_MACROS)] == list(range(N_MACROS))
    assert sorted(to_real(BLUE, m) for m in range(N_MACROS)) == list(range(N_MACROS))
    assert to_real(BLUE, PLACE_BLOCK + 0) == PLACE_BLOCK + 2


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


def test_robot_parameters_are_observed_from_own_view():
    sim = Sim(seed=0, perf=(1.0, {"robot_speed": 1.2, "flip_time": 0.8}))
    c = sim.cfg
    want = lambda f: [getattr(c, k) * f.get(k, 1.0) / SPEED_SCALE if k == "robot_speed"
                      else getattr(c, k) / f.get(k, 1.0) / TIME_SCALE for k in PERF_KEYS]
    own, opp = slice(8, 1 + ROBOT_DIM), slice(8 + ROBOT_DIM, 1 + 2 * ROBOT_DIM)
    red, blue = encode(sim, RED), encode(sim, BLUE)
    np.testing.assert_allclose(red[own], want({}), rtol=1e-6)
    np.testing.assert_allclose(red[opp], want({"robot_speed": 1.2, "flip_time": 0.8}), rtol=1e-6)
    np.testing.assert_allclose(blue[own], red[opp])
    np.testing.assert_allclose(blue[opp], red[own])


def test_opponent_intent_is_observed_and_mirrored():
    m = Match(seed=0)
    assert not encode(m.sim, RED)[OPP:].any()
    m.run()
    m.assign(BLUE, PLACE_BLOCK + 2)  # 蓝方去自己的 2 号专属处
    m.assign(RED, FLIP_TOP + 9)
    for _ in range(20):
        m.sim.step({})
    red, blue = encode(m.sim, RED), encode(m.sim, BLUE)
    kind, site, age = red[OPP:OPP + N_KINDS], red[OPP + N_KINDS:OPP + MACRO_DIM], red[OPP + MACRO_DIM]
    assert kind.argmax() == PLACE_BLOCK and kind.sum() == 1
    assert site.argmax() == 2 and site.sum() == 1
    assert age == pytest.approx(2.0 / 20)
    # 蓝方视角下红方的目标 9 号镜像成 7 号
    assert blue[OPP:OPP + N_KINDS].argmax() == PLACE_BLOCK + 2
    assert blue[OPP + N_KINDS:OPP + MACRO_DIM].argmax() == 7
    m.assign(BLUE, PLACE_STONE)
    red = encode(m.sim, RED)
    assert red[OPP:OPP + N_KINDS].argmax() == N_KINDS - 1 and not red[OPP + N_KINDS:OPP + MACRO_DIM].any()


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
