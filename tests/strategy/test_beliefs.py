"""WorldModel 完整版（设计第 7 节）：塔位信念、对手跟踪、事件推断、意图基线、补给与比分的不确定性。"""
import math

import numpy as np
import pytest

from common.config import PERF_KEYS, Config
from common.detections import ActionRecord, FrameDetections, MoverObs, SelfInfo, TowerObs, TransferObs
from common.field import BLUE, RED, SITES, START, TRANSFER
from common.rules import BLOCK, TOP, TOWER_STATES, tower_state_index
from common.worldstate import Holding, intent_index
from strategy.intent import IntentModel
from strategy.towers import N_LAYERS, TowerBeliefs, p_unlock
from strategy.tracker import LOST_STD, OpponentTracker
from strategy.world_model import WorldModel

CFG = Config()
ME = (*START[RED], 0.0)
OPP_START = START[BLUE]
# 对方可以用的公共 L1 建塔处里靠北的一座，以及对方半场的一个远离它的位置
PUBLIC_L1 = max((s for s in SITES if s.owner is None and s.level == 1), key=lambda s: s.x)
OPP_OWN = next(s for s in SITES if s.owner == BLUE)


def one_hot(n, i):
    v = np.zeros(n)
    v[i] = 1.0
    return v


def tower_obs(site, blocks=(), top=None, visible=(1.0, 1.0, 1.0)):
    layers = [one_hot(3, blocks[i] + 1 if len(blocks) > i else 0) for i in (0, 1)]
    return TowerObs(site, visible, layers[0], layers[1], one_hot(4, 0 if top is None else top + 1))


def frame(t, towers=(), transfers=(), movers=(), pedestal=None):
    return FrameDetections(t, "cam", None, list(towers), pedestal, list(transfers), list(movers), None)


def mover(x, y, level=1, holding=None):
    return MoverObs(x, y, np.zeros((2, 2)), level, 700.0, 1.0, holding)


def info(t, finished=()):
    perf = {k: float(getattr(CFG, k)) for k in PERF_KEYS}
    return SelfInfo(t, RED, None, 1, 0.0, 0, None, None, list(finished), perf)


def transfer(owner, blocks, tops, stone=0.0):
    cap = CFG.transfer_capacity + 1
    return TransferObs(owner, one_hot(cap, blocks), one_hot(cap, tops), stone)


def model():
    return WorldModel(RED, CFG, ME, opponent_start=OPP_START)


def stand_near(site, dist=700.0):
    """对方 BR 站在建塔处旁（对方半场一侧）的位置。"""
    return site.x, site.y - dist if site.y <= 0 else site.y - dist


def at_least(tb, n):
    return float(tb.probs[N_LAYERS >= n].sum())


# ---------- 塔位信念 ----------

def test_tower_state_never_shrinks():
    """长高后再收到"更矮"的观测（误检）、或长时间无人看守，层数 ≥ k 的概率都不下降。"""
    wm = model()
    site = PUBLIC_L1.id
    history = []
    obs = [((RED,), None), ((), None), ((RED, BLUE), None), ((RED,), None), ((RED, BLUE), RED), ((), None)]
    for k, (blocks, top) in enumerate(obs):
        wm.update(frame(1.0 + 3 * k, towers=[tower_obs(site, blocks, top)]))
        wm.update_self(info(2.0 + 3 * k))
        tb = wm.state().towers[site]
        history.append([at_least(tb, n) for n in (1, 2)] + [1 - tb.probs[[i for i, (_, t) in enumerate(TOWER_STATES)
                                                                         if t is None]].sum()])
    history = np.array(history)
    assert (np.diff(history, axis=0) >= -1e-9).all(), history
    final = wm.state().towers[site]
    # 最后一次观测之后对手没被看到，塔顶可能已被翻转，但塔仍是红蓝两块加塔顶
    assert final.probs[[tower_state_index((RED, BLUE), c) for c in (RED, BLUE)]].sum() > 0.99


def test_partial_visibility_weakens_evidence():
    full, part = TowerBeliefs(), TowerBeliefs()
    full.observe(0, tower_obs(0, (RED,)))
    part.observe(0, tower_obs(0, (RED,), visible=(0.1, 0.0, 0.0)))
    i = tower_state_index((RED,), None)
    assert full.probs[0, i] > 0.99 and 0 < part.probs[0, i] < full.probs[0, i]
    nothing = TowerBeliefs()
    assert not nothing.observe(0, tower_obs(0, (RED,), visible=(0.0, 0.0, 0.0)))
    assert nothing.probs[0, 0] == 1


def test_seeing_only_the_base_keeps_belief_about_upper_layers():
    """一直只看到塔基：已知的"没有塔顶"、已知的塔顶归属都不因此变得不确定。"""
    for top in (None, RED):
        b = TowerBeliefs()
        for _ in range(3):
            b.observe(0, tower_obs(0, (RED, BLUE), top))
        b.locked[0] = None
        for _ in range(100):
            b.observe(0, tower_obs(0, (RED, BLUE), top, visible=(1.0, 0.0, 0.0)))
        assert b.probs[0, tower_state_index((RED, BLUE), top)] > 0.99


def test_seeing_only_an_upper_layer_still_catches_up():
    """只看到中段也足以说明塔基已经存在；塔顶被翻转时只看塔顶即可更新。"""
    b = TowerBeliefs()
    for _ in range(3):
        b.observe(0, tower_obs(0, (RED, BLUE), visible=(0.0, 0.5, 0.0)))
    assert b.probs[0][[tower_state_index((c, BLUE), None) for c in (RED, BLUE)]].sum() > 0.99
    b = TowerBeliefs()
    b.observe(0, tower_obs(0, (RED, BLUE), RED))
    for _ in range(5):
        b.observe(0, tower_obs(0, (RED, BLUE), BLUE, visible=(0.0, 0.0, 0.3)))
    assert b.probs[0, tower_state_index((RED, BLUE), BLUE)] > 0.99


def test_weakly_visible_change_still_counts_as_one_opponent_event():
    """塔基只露出一点，信念要几帧才跟上：仍推断出一次（且只有一次）对方放块。

    中段始终没看到，对手可能放了中段只是预测，不算事件。
    """
    wm = model()
    wm._opp_holding = Holding.known(2, False, False)
    site, steps = PUBLIC_L1.id, []
    for k in range(20):
        wm.update(frame(1.0 + 0.1 * k, towers=[tower_obs(site, (BLUE,), visible=(0.07, 0.0, 0.0))]))
        steps.append(wm._towers.p_layers(site)[BLUE][0])
    assert np.diff([0, *steps]).max() < 0.5 and steps[-1] > 0.95   # 没有哪一帧单独跨过事件阈值
    assert wm._opp_holding.blocks.argmax() == 1


def _hold_blocks_then_lose(wm, x, y, t=2.0):
    """对方 BR 在 (x, y) 被看到几帧、手里两块地块，之后离开视野。"""
    for k in range(4):
        wm.update(frame(t + 0.1 * k, movers=[mover(x, y, holding=Holding.known(2, False, False))]))
    return t + 0.3


def test_unseen_tower_uncertainty_grows_with_opponent_reachability():
    site = PUBLIC_L1
    near, far = model(), model()
    t0 = _hold_blocks_then_lose(near, *stand_near(site))
    _hold_blocks_then_lose(far, OPP_START[0], OPP_START[1])
    for wm in (near, far):
        for k in range(1, 81):                  # 8 s 看不到对手，也看不到塔
            wm.update(frame(t0 + 0.1 * k))
    p_near = at_least(near.state().towers[site.id], 1)
    p_far = at_least(far.state().towers[site.id], 1)
    assert p_near > p_far > 0
    assert p_near > 0.2
    # 对方不能进的本方专属建塔处保持确定
    own = next(s for s in SITES if s.owner == RED)
    assert near.state().towers[own.id].probs[0] == 1


def test_visible_opponent_away_from_site_does_not_change_it():
    wm = model()
    x, y = OPP_START
    for k in range(50):
        wm.update(frame(2.0 + 0.1 * k, movers=[mover(x, y, holding=Holding.known(2, False, False))]))
    assert wm.state().towers[PUBLIC_L1.id].probs[0] == pytest.approx(1)


def test_own_failed_place_is_soft_evidence():
    wm = model()
    wm.update_self(info(9.0, finished=[ActionRecord(("place", PUBLIC_L1.id), 7.0, 9.0, False)]))
    tb = wm.state().towers[PUBLIC_L1.id]
    assert tb.p_open() < 0.8 and tb.probs.sum() == pytest.approx(1)


def test_own_place_moves_unseen_tower_but_not_already_observed_one():
    wm = model()
    s = PUBLIC_L1.id
    wm.update_self(info(9.0, finished=[ActionRecord(("place", s), 7.0, 9.0, True)]))
    assert wm.state().towers[s].probs[tower_state_index((RED,), None)] > 0.99
    wm = model()
    wm.update(frame(9.0, towers=[tower_obs(s, (RED,))]))     # 帧先到并已反映这次放块
    wm.update_self(info(9.0, finished=[ActionRecord(("place", s), 7.0, 9.0, True)]))
    assert wm.state().towers[s].probs[tower_state_index((RED,), None)] > 0.99


def test_unlock_is_probability_from_beliefs():
    p = np.zeros(len(SITES))
    pub = [s.id for s in SITES if s.owner is None]
    own = next(s.id for s in SITES if s.owner == RED)
    p[pub[0]], p[own] = 1.0, 0.5
    assert p_unlock(p, RED) == pytest.approx(0.5)
    assert p_unlock(p, BLUE) == 0
    p[own] = 1.0
    assert p_unlock(p, RED) == pytest.approx(1.0)


# ---------- 对手跟踪 ----------

def test_tracker_loses_position_and_rejects_far_false_positive():
    tr = OpponentTracker(BLUE, CFG)
    tr.predict(1.0)
    tr.update(mover(0.0, -2500.0), 1.0)
    for k in range(1, 4):
        tr.predict(1.0 + 0.1 * k)
        tr.update(mover(150.0 * k, -2500.0), 1.0 + 0.1 * k)
    assert tr.s[2] == pytest.approx(1500.0, rel=0.2)
    t = 1.3 + 0.1
    tr.predict(t)
    assert tr.associate([mover(-2000.0, -1000.0)], t) is None          # 门外：不关联
    assert tr.associate([mover(600.0, -2500.0), mover(0.0, 2500.0)], t) is not None
    tr.predict(t + 1.0)
    assert tr.known and math.sqrt(tr.P[0, 0]) > 500
    tr.predict(t + 10.0)
    assert not tr.known and math.sqrt(tr.P[0, 0]) > LOST_STD


def test_opponent_unknown_after_long_absence():
    wm = model()
    wm.update(frame(2.0, movers=[mover(0.0, -2500.0)]))
    wm.update_self(info(3.0))
    o = wm.state().opponent
    assert o.x is not None and not o.visible
    wm.update_self(info(20.0))
    o = wm.state().opponent
    assert o.x is None and o.pos_cov is None and o.last_seen == 2.0


def test_ground_mover_is_not_opponent():
    wm = WorldModel(RED, CFG, ME)
    wm.update(frame(2.0, movers=[mover(-1300.0, -3900.0, level=0)]))   # 对方 TR 在地面上
    assert wm.state().opponent.last_seen is None


def test_opponent_speed_estimate():
    wm = model()
    for k in range(6):
        wm.update(frame(2.0 + 0.1 * k, movers=[mover(-2000.0 + 200.0 * k, -2200.0)]))
    o = wm.state().opponent
    assert o.perf["robot_speed"] == pytest.approx(2000.0, rel=1e-6) and o.perf_conf["robot_speed"] > 0.5


# ---------- 事件推断 ----------

def test_opponent_place_reduces_its_holding_and_times_the_action():
    wm = model()
    site = PUBLIC_L1
    x, y = stand_near(site)
    wm.update(frame(2.0, towers=[tower_obs(site.id)]))
    for k in range(3):
        wm.update(frame(2.1 + 0.1 * k, movers=[mover(x, y, holding=Holding.known(1, False, False))]))
    held = wm.state().opponent.holding.blocks.copy()
    assert held[1] > 0.8
    # 对手停在塔旁 2.0 s，之后塔上出现对方颜色的塔基，然后它离开
    t = 2.4
    for k in range(20):
        t += 0.1
        wm.update(frame(t, movers=[mover(x, y)]))
    t += 0.1
    wm.update(frame(t, towers=[tower_obs(site.id, (BLUE,))], movers=[mover(x, y)]))
    h = wm.state().opponent.holding
    assert h.blocks[0] > 0.99
    for k in range(3):
        t += 0.1
        wm.update(frame(t, movers=[mover(x - 300.0 * (k + 1), y)]))
    o = wm.state().opponent
    assert o.perf_conf["place_base_time"] > 0
    assert o.perf["place_base_time"] == pytest.approx(2.3, abs=0.3)


def test_opponent_top_and_flip_events():
    wm = model()
    l2 = next(x for x in SITES if x.owner is None and x.level == 2)
    wm.update(frame(2.0, towers=[tower_obs(l2.id, (RED, BLUE), RED), tower_obs(PUBLIC_L1.id, (BLUE, BLUE))]))
    for k in range(8):   # 看到对手手里有天空块
        wm.update(frame(2.1 + 0.1 * k, movers=[mover(0.0, -2200.0, holding=Holding.known(0, True, False))]))
    assert wm.state().opponent.holding.top > 0.99
    wm.update(frame(3.0, towers=[tower_obs(l2.id, (RED, BLUE), BLUE)]))   # 翻转：不消耗天空块
    assert wm.state().opponent.holding.top > 0.99
    wm.update(frame(4.0, towers=[tower_obs(PUBLIC_L1.id, (BLUE, BLUE), BLUE)]))
    assert wm.state().opponent.holding.top == 0                             # 放塔顶：消耗天空块


def test_opponent_transfer_pick_and_return():
    wm = model()
    t0 = CFG.tr_first_delivery + 0.5           # 第一批 (2, 0) 已送达
    wm.update(frame(t0, transfers=[transfer(BLUE, 2, 0)]))
    wm.update(frame(t0 + 2.0, transfers=[transfer(BLUE, 1, 0)]))
    n = lambda: float(np.dot(np.arange(3), wm.state().opponent.holding.blocks))
    picked = n()
    assert wm.state().opponent.holding.blocks[0] < 1e-6 and picked >= 1   # 取了一个地块（另有推测的取料）
    wm.update(frame(t0 + 4.0, transfers=[transfer(BLUE, 2, 0)]))   # TR 不送料的时段数量增加 → 还料
    assert n() < picked - 0.5


def test_opponent_delivered_lower_bound_counts_toward_score():
    wm = model()
    wm.update(frame(7.0, transfers=[transfer(BLUE, 4, 2)]))   # 比送料表多：以目击为准
    st = wm.state()
    assert st.score[1] >= CFG.carry_points * 6


def test_opponent_unseen_pick_is_predicted_from_intent():
    wm = model()
    x, y = TRANSFER[BLUE][0], TRANSFER[BLUE][1] + 450
    wm.update(frame(CFG.tr_first_delivery + 0.1, movers=[mover(x, y)]))
    for k in range(1, 60):
        wm.update(frame(CFG.tr_first_delivery + 0.1 + 0.1 * k))
    assert wm.state().opponent.holding.blocks[0] < 0.9


# ---------- 意图 ----------

def test_intent_prefers_reachable_valuable_target():
    im = IntentModel(RED, CFG)
    towers = np.zeros((len(SITES), len(TOWER_STATES)))
    towers[:, 0] = 1.0
    s = next(x for x in SITES if x.owner is None and x.level == 2)
    towers[s.id] = 0
    towers[s.id, tower_state_index((BLUE, BLUE), None)] = 1.0
    perf = {k: float(getattr(CFG, k)) for k in PERF_KEYS}
    holding = Holding.known(0, True, False)
    intent, eta, _ = im((s.x + 600, s.y - 600), (0.0, 0.0), 2, perf, holding, towers, np.array([1.0, 0, 0]), 1.0, 0.0)
    assert int(np.argmax(intent)) == intent_index("place_top", s.id)
    assert eta[intent_index("place_top", s.id)] == pytest.approx(0.0)
    assert intent.sum() == pytest.approx(1)
    # 对方不能在本方专属建塔处做任何动作
    own = next(x for x in SITES if x.owner == RED)
    assert intent[intent_index("place_block", own.id)] < 1e-3


def test_intent_follows_heading():
    im = IntentModel(RED, CFG)
    towers = np.zeros((len(SITES), len(TOWER_STATES)))
    towers[:, 0] = 1.0
    perf = {k: float(getattr(CFG, k)) for k in PERF_KEYS}
    h = Holding.known(1, False, False)
    north, south = (max(SITES, key=lambda s: s.x if s.owner == BLUE else -1e9),
                    min(SITES, key=lambda s: s.x if s.owner == BLUE else 1e9))
    pos = (0.0, -2200.0)
    a, *_ = im(pos, (1500.0, 0.0), 1, perf, h, towers, np.array([1.0, 0, 0]), 1.0, 0.0)
    b, *_ = im(pos, (-1500.0, 0.0), 1, perf, h, towers, np.array([1.0, 0, 0]), 1.0, 0.0)
    i, j = intent_index("place_block", north.id), intent_index("place_block", south.id)
    assert a[i] > b[i] and b[j] > a[j]


def test_world_model_outputs_intent_and_eta():
    wm = model()
    wm.update(frame(2.0, movers=[mover(-2000.0, -2200.0, holding=Holding.known(1, False, False))]))
    wm.update_self(info(3.0))
    o = wm.state().opponent
    assert o.intent.sum() == pytest.approx(1) and o.intent[intent_index("other")] < 1
    assert not np.isnan(o.eta[intent_index("place_block", OPP_OWN.id)])


# ---------- 本方补给、比分 ----------

def test_schedule_weight_drops_when_observations_disagree():
    wm = model()
    t = CFG.tr_first_delivery + 0.1
    for k in range(4):   # TR 被卡住：每次看传递区都是空的
        wm.update_self(info(t + CFG.tr_period * k))
        wm.update(frame(t + CFG.tr_period * k + 0.05, transfers=[transfer(RED, 0, 0)]))
    wm.update_self(info(t + CFG.tr_period * 4))
    s = wm.state().supply
    assert 0 < s.blocks + s.tops < 1      # 按表本该送来一批，权重已降低


def test_discard_and_return_update_holding_and_supply():
    wm = model()
    wm.update_self(info(8.0, finished=[ActionRecord(("pick", BLOCK), 6.5, 7.5, True),
                                       ActionRecord(("pick", BLOCK), 7.5, 8.0, True)]))
    st = wm.state()
    assert st.me.holding.blocks[2] == 1 and st.supply.blocks == 0
    wm.update_self(info(12.0, finished=[ActionRecord(("return", BLOCK), 10.0, 12.0, True)]))
    st = wm.state()
    assert st.me.holding.blocks[1] == 1 and st.supply.blocks == 1
    wm.update_self(info(23.0, finished=[ActionRecord(("discard",), 13.0, 23.0, True)]))
    st = wm.state()
    assert st.me.holding.blocks[0] == 1 and st.supply.blocks == 1 + 1   # 丢弃不回传递区；18 s 送到 (1,1)
    assert st.supply.tops == 1


def test_score_std_reflects_uncertainty():
    wm = model()
    assert wm.state().score_std == pytest.approx(0)
    t0 = _hold_blocks_then_lose(wm, *stand_near(PUBLIC_L1))
    for k in range(1, 81):
        wm.update(frame(t0 + 0.1 * k))
    assert wm.state().score_std > 1
