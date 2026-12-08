import math

import numpy as np
import pytest

from common.field import BLUE, RED, SITES, legal
from common.rules import tower_state_index
from common.worldstate import Holding
from common.detections import FrameDetections, TowerObs
from simulation.arena import pilot as pilot_mod
from simulation.arena.baselines import NAMES, make
from simulation.arena.match import Match, play
from simulation.arena.sim import BLOCK, Tower
from strategy.actions import GAZE_AUTO, GAZE_SITE, PLACE_BLOCK, WAIT, Decision


def _one_hot(n, i):
    v = np.zeros(n)
    v[i] = 1.0
    return v


def _hold_block(m, x, y, towers=()):
    """红方 BR 已入场、站在 (x, y)、手持一个地块；向红方 WorldModel 注入一帧：手持 1 块 + 给定塔位观测。"""
    sim = m.sim
    r = sim.robots[RED]
    r.action, r.level, r.x, r.y, r.items = None, 1, x, y, [BLOCK]
    frame = FrameDetections(sim.t, "gimbal", None, list(towers), None, [], [],
                            Holding.known(1, False, False))
    seat = m.seats[RED]
    seat.world.update(frame)
    seat.ws = seat.world.state()


def setup_holding_block_believing_tower4_has_base(m):
    x, y = 2200.0, 2200.0
    _hold_block(m, x, y, [TowerObs(4, (1, 1, 1), _one_hot(3, 1 + RED), _one_hot(3, 0), _one_hot(4, 0))])
    s = SITES[4]
    d = math.hypot(s.x - x, s.y - y)
    m.sim.robots[RED].heading = ((x - s.x) / d, (y - s.y) / d)  # 背对 4 号


def drive(m, policies, until, limit=60.0):
    """循环 run() / pending() / assign()；不在 policies 里的队伍用规则基线 l2（Match 需以 truth 标记）。"""
    base = make("l2")
    assert all(m.seats[t].uses_truth == (t not in policies) for t in (RED, BLUE))
    while not until():
        assert not m.sim.done and m.sim.t < limit
        for t in m.pending():
            d = policies[t](m.world_state(t)) if t in policies else Decision(base(m.sim, t), GAZE_AUTO)
            m.assign(t, d)
        if until():
            break
        m.run()


def test_premise_failure_triggers_redecision_with_aborted_status():
    seen = []

    def policy(ws):
        seen.append(ws)
        if len(seen) == 1:
            return Decision(PLACE_BLOCK + 4, GAZE_SITE + 4)
        return Decision(WAIT, GAZE_AUTO)

    m = Match(seed=0, truth=(False, True))
    setup_holding_block_believing_tower4_has_base(m)   # 本方手持地块；WorldModel 里 4 号为 1 个红塔基
    m.sim.towers[4] = Tower([RED, BLUE])               # 真值：对手已放中段
    drive(m, {RED: policy}, until=lambda: len(seen) >= 2)
    assert seen[0].towers[4].probs[tower_state_index((RED,), None)] == 1
    ws = seen[1]
    assert ws.t - seen[0].t < m.sim.cfg.decision_period   # 是前提失效触发，不是周期触发
    assert ws.me.last.macro == PLACE_BLOCK + 4 and ws.me.last.status == "aborted"
    assert ws.me.current is None
    assert ws.towers[4].probs[tower_state_index((RED, BLUE), None)] == 1
    assert ws.me.holding.blocks[1] == 1                  # 块还在手里，策略据此重新选择
    assert m.sim.robots[RED].items == [BLOCK]


def _hold_block_at_start(m):
    r = m.sim.robots[RED]
    _hold_block(m, r.x, r.y)


def test_same_macro_on_period_does_not_restart():
    m = Match(seed=0, truth=(False, True))
    _hold_block_at_start(m)
    pilot = m.seats[RED].pilot
    calls = []

    def policy(ws):
        calls.append((ws.t, pilot.t0 if not pilot.idle else None))
        return Decision(PLACE_BLOCK + 4, GAZE_SITE + 4)

    drive(m, {RED: policy}, until=lambda: pilot.status.last is not None)
    assert pilot.status.last.macro == PLACE_BLOCK + 4 and pilot.status.last.status == "ok"
    assert m.sim.towers[4].blocks == [RED]
    running = [t0 for _, t0 in calls[1:]]
    assert len(running) >= 3 and set(running) == {calls[0][0]}   # 同一动作不重新开始
    assert pilot.status.last.started == calls[0][0]


def test_period_trigger_every_second():
    m = Match(seed=0, truth=(False, True))
    _hold_block_at_start(m)
    calls = []

    def policy(ws):
        calls.append(ws.t)
        return Decision(PLACE_BLOCK + 4, GAZE_SITE + 4)

    drive(m, {RED: policy}, until=lambda: len(calls) >= 4)
    gaps = np.diff(calls)
    dt = m.sim.cfg.dt
    assert np.all(np.abs(gaps - m.sim.cfg.decision_period) <= dt + 1e-9)


def test_truth_policy_aborts_when_truth_premise_fails():
    m = Match(seed=0, truth=(True, True))
    _hold_block_at_start(m)
    seat = m.seats[RED]
    m.assign(RED, Decision(PLACE_BLOCK + 4))
    assert m.pending() == []
    m.sim.towers[4] = Tower([BLUE, BLUE])
    m.sim.step({})
    assert m.pending() == [RED]
    assert seat.pilot.idle and seat.pilot.status.last.status == "aborted"
    assert m.world_state(RED) is seat.ws                 # 与 Pilot 用的是同一个 WorldState
    assert seat.ws.me.last.status == "aborted" and seat.ws.me.current is None


@pytest.mark.parametrize("a", NAMES)
@pytest.mark.parametrize("b", NAMES)
def test_baselines_still_play_full_matches(a, b):
    sim = play([make(a, 1), make(b, 2)], seed=5)
    assert sim.done
    for site, tw in zip(SITES, sim.towers):
        assert len(tw.blocks) <= 2
        assert tw.top is None or len(tw.blocks) == 2
        assert site.owner is None or all(t == site.owner for t in tw.blocks)
    for r in sim.robots:
        assert len(r.items) <= sim.cfg.carry_limit
        assert legal(r.team, r.level, r.x, r.y, sim.cfg.robot_radius - 10)
    assert max(sim.scores()) > 200


def test_simultaneous_decisions_do_not_see_each_other(monkeypatch):
    log = []
    original = pilot_mod.Pilot.set

    def logged_set(self, sim, decision):
        log.append(("set", sim.t, self.team))
        return original(self, sim, decision)

    monkeypatch.setattr(pilot_mod.Pilot, "set", logged_set)

    def spy(sim, team):
        log.append(("decide", sim.t, team))
        return WAIT

    spy.uses_truth = True
    play([spy, spy], seed=0)
    first = [e for e in log if e[1] == log[0][1]]
    assert [e[0] for e in first] == ["decide", "decide", "set", "set"]
    assert {e[2] for e in first[:2]} == {RED, BLUE}
