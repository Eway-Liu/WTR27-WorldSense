import math

import numpy as np
import pytest

from common.config import Config
from common.field import BLUE, RED, SITES, START
from common.rules import tower_state_index
from common.worldstate import INTENT_KINDS, N_INTENTS, Holding, MacroStatus, WorldState, intent_index
from simulation.arena.match import Match
from strategy.actions import (GAZE_AUTO, GAZE_SCAN, GAZE_SELF, GAZE_SITE, MIRROR, N_MACROS, N_SITES, PICK_BLOCK, PLACE_BLOCK, Decision,
                              gaze_to_real, to_real)
from strategy.mask import mask
from strategy.obs import (INTENT, LAST, MACRO_DIM, OBS_DIM, STATUSES, TOWER_DIM, TOWERS, encode, encode_mask)

CFG = Config()


def initial(team):
    """开局 WorldState：位置与朝向按东西镜像。"""
    x, y = START[team]
    return WorldState.initial(team, CFG, x, y, math.atan2(-y, 0.0))


def test_mirror_matches_geometry():
    for i, j in enumerate(MIRROR):
        a, b = SITES[i], SITES[j]
        assert (a.x, a.y, a.level) == (b.x, -b.y, b.level)
        assert a.owner == (None if b.owner is None else 1 - b.owner)


def test_action_mapping():
    assert [to_real(RED, m) for m in range(N_MACROS)] == list(range(N_MACROS))
    assert sorted(to_real(BLUE, m) for m in range(N_MACROS)) == list(range(N_MACROS))
    assert to_real(BLUE, PLACE_BLOCK + 1) == PLACE_BLOCK + 8


def own_first(gaze):
    """确定性 WorldState 策略（网络视角）：能在本方专属建塔处放就放，否则拿料，否则等待；云台固定看 gaze。"""
    def policy(ws):
        legal = encode_mask(ws, CFG)
        own = [PLACE_BLOCK + i for i in range(N_SITES) if SITES[i].owner == RED]
        m = next((a for a in own + [PICK_BLOCK] if legal[a]), 0)
        return Decision(to_real(ws.team, m), gaze_to_real(ws.team, gaze))
    return policy


@pytest.mark.parametrize("gaze", [GAZE_AUTO, GAZE_SCAN, GAZE_SELF], ids=["AUTO", "SCAN", "SELF"])
def test_both_teams_see_a_mirrored_game_identically(gaze):
    # 同一个确定性策略镜像对战，双方每次决策时看到的观测与掩码应完全相同（含云台 ±π 接缝、扫描方向、看自己）
    m = Match(seed=0)
    pol = own_first(gaze)
    seen = {RED: [], BLUE: []}
    while not m.sim.done and m.sim.t < 25:
        todo = []
        for t in m.pending():
            ws = m.world_state(t)
            seen[t].append((ws.t, encode(ws, CFG), encode_mask(ws, CFG)))
            todo.append((t, pol(ws)))
        for t, d in todo:
            m.assign(t, d)
        m.run()
    assert len(seen[RED]) == len(seen[BLUE]) > 5
    for (t1, o1, k1), (t2, o2, k2) in zip(seen[RED], seen[BLUE]):
        assert t1 == t2 and o1.shape == (OBS_DIM,)
        np.testing.assert_allclose(o1, o2, atol=1e-6)
        assert (k1 == k2).all()
    assert any(o[LAST][:MACRO_DIM].any() for _, o, _ in seen[RED])
    assert any(k[PLACE_BLOCK:PLACE_BLOCK + N_SITES].any() for _, _, k in seen[RED])
    r, b = m.sim.robots
    assert r.gimbal == pytest.approx(-b.gimbal) and r.gimbal_self == b.gimbal_self


def test_tower_probs_are_relative_to_own_colour():
    i = next(s.id for s in SITES if s.owner is None and s.y > 0)
    red, blue = initial(RED), initial(BLUE)
    for ws, site, colour in ((red, i, RED), (blue, MIRROR[i], BLUE)):
        tb = ws.towers[site]
        tb.probs[:] = 0
        tb.probs[tower_state_index((colour,), None)] = 1
        tb.last_seen = 0.0
    a, b = encode(red, CFG), encode(blue, CFG)
    np.testing.assert_allclose(a, b, atol=1e-6)
    tower = a[TOWERS][i * TOWER_DIM:(i + 1) * TOWER_DIM]
    assert tower[tower_state_index((RED,), None)] == 1 and tower[:-1].sum() == 1

    # 对方颜色的塔基在本方视角下是"对方"状态
    blue.towers[MIRROR[i]].probs[:] = 0
    blue.towers[MIRROR[i]].probs[tower_state_index((RED,), None)] = 1
    tower = encode(blue, CFG)[TOWERS][i * TOWER_DIM:(i + 1) * TOWER_DIM]
    assert tower[tower_state_index((BLUE,), None)] == 1


def test_intent_is_mirrored():
    rng = np.random.default_rng(0)
    red, blue = initial(RED), initial(BLUE)
    red.opponent.intent = rng.dirichlet(np.ones(N_INTENTS))
    blue.opponent.intent = red.opponent.intent.copy()
    for k in INTENT_KINDS:
        for i in range(N_SITES):
            blue.opponent.intent[intent_index(k, MIRROR[i])] = red.opponent.intent[intent_index(k, i)]
    np.testing.assert_allclose(encode(red, CFG), encode(blue, CFG), atol=1e-6)
    assert not np.allclose(red.opponent.intent, blue.opponent.intent)
    np.testing.assert_allclose(encode(red, CFG)[INTENT], red.opponent.intent, atol=1e-6)


def test_aborted_status_is_encoded():
    ws = initial(BLUE)
    ws.me.last = MacroStatus(PLACE_BLOCK + 1, GAZE_SITE + 1, "aborted", 1.0, 2.0)
    last = encode(ws, CFG)[LAST]
    status = last[MACRO_DIM:MACRO_DIM + len(STATUSES)]
    assert status.tolist() == [s == "aborted" for s in STATUSES]
    # 蓝方真实 1 号建塔处在网络视角下是镜像后的编号
    assert last[PLACE_BLOCK] == 1 and last[MACRO_DIM - N_SITES + MIRROR[1]] == 1


def test_encode_has_fixed_size():
    ws = initial(RED)
    assert encode(ws, CFG).shape == (OBS_DIM,) and encode(ws, CFG).dtype == np.float32
    ws.me.current = MacroStatus(PICK_BLOCK, GAZE_AUTO, "running", 0.0, None)
    ws.opponent.x, ws.opponent.y, ws.opponent.last_seen, ws.opponent.visible = 0.0, -2000.0, 0.0, True
    ws.supply.stone_eta, ws.supply.stock_age, ws.supply.next_delivery = 30.0, 1.0, math.inf
    obs = encode(ws, CFG)
    assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all()


def test_mask_is_in_network_frame():
    ws = initial(BLUE)
    ws.me.holding = Holding.known(1, False, False)
    real, net = mask(ws, CFG), encode_mask(ws, CFG)
    assert net.shape == (N_MACROS,) and net.dtype == bool
    assert [net[m] for m in range(N_MACROS)] == [real[to_real(BLUE, m)] for m in range(N_MACROS)]
    # 蓝方的专属建塔处在网络视角下就是"本方专属"（红方编号）
    own = [i for i in range(N_SITES) if SITES[i].owner == RED]
    assert all(net[PLACE_BLOCK + i] for i in own)
    assert gaze_to_real(BLUE, gaze_to_real(BLUE, GAZE_SITE + 1)) == GAZE_SITE + 1


def test_pedestal_is_relative_to_own_colour():
    from strategy.obs import PEDESTAL
    red, blue = initial(RED), initial(BLUE)
    red.pedestal[:] = [0.1, 0.7, 0.2]      # 红方看：多半是本方
    blue.pedestal[:] = [0.1, 0.2, 0.7]     # 蓝方看：多半是本方
    a, b = encode(red, CFG), encode(blue, CFG)
    np.testing.assert_allclose(a[PEDESTAL], [0.1, 0.7, 0.2])
    np.testing.assert_allclose(b[PEDESTAL], [0.1, 0.7, 0.2])


def test_switched_status_is_encoded_apart_from_aborted():
    ws = initial(RED)
    ws.me.last = MacroStatus(PICK_BLOCK, 0, "switched", 1.0, 2.0)
    status = encode(ws, CFG)[LAST][MACRO_DIM:MACRO_DIM + len(STATUSES)]
    assert status.tolist() == [s == "switched" for s in STATUSES] and "aborted" in STATUSES
