import copy
import dataclasses

import numpy as np
import pytest

from common.config import Config, PERF_KEYS
from common.field import BLUE, RED, SITES
from common.rules import BLOCK, TOP, tower_state_index
from common.worldstate import Holding
from strategy.world_model import WorldModel
from common.detections import (ActionRecord, FrameDetections, Localization, MoverObs, Odometry,
                              PedestalObs, SelfInfo, TowerObs, TransferObs)

CFG = Config()
START = (-1300.0, 2500.0, 0.0)
OWN_SITE = next(s.id for s in SITES if s.owner == RED)
PUBLIC_SITE = next(s.id for s in SITES if s.owner is None)


def _onehot(name, n=3):
    v = np.zeros(n)
    v[{None: 0, "red": 1, "blue": 2, "side": 3}[name]] = 1.0
    return v


def tower_obs(site, base=None, middle=None, top=None):
    return TowerObs(site, (1.0, 1.0, 1.0), _onehot(base), _onehot(middle), _onehot(top, 4))


def frame(t, towers=(), pedestal=None, transfers=(), movers=(), localization=None,
          self_holding=None):
    return FrameDetections(t, "cam", localization, list(towers), pedestal, list(transfers),
                           list(movers), self_holding)


def info(t, odometry=None, finished=(), level=1):
    perf = {k: float(getattr(CFG, k)) for k in PERF_KEYS}
    return SelfInfo(t, RED, odometry, level, 0.0, 0, None, None, list(finished), perf)


def make():
    return WorldModel(RED, CFG, START)


def test_tower_takes_latest_observation():
    wm = make()
    wm.update(frame(t=1.0, towers=[tower_obs(4, base="blue")]))
    tb = wm.state().towers[4]
    assert tb.probs[tower_state_index((BLUE,), None)] == pytest.approx(1, abs=1e-3) and tb.last_seen == 1.0


def test_older_frame_does_not_overwrite_newer():
    wm = make()
    wm.update(frame(t=2.0, towers=[tower_obs(4, base="blue", middle="red")]))
    wm.update(frame(t=1.5, towers=[tower_obs(4, base="blue")]))
    assert wm.state().towers[4].probs[tower_state_index((BLUE, RED), None)] == pytest.approx(1, abs=1e-3)


def test_unseen_tower_keeps_last_state():
    wm = make()
    wm.update(frame(t=1.0, towers=[tower_obs(4, base="red")]))
    wm.update(frame(t=2.0, towers=[tower_obs(3, base="blue")]))
    tb = wm.state().towers[4]
    assert tb.probs[tower_state_index((RED,), None)] == pytest.approx(1, abs=1e-2) and tb.last_seen == 1.0


def test_side_top_counts_as_no_top_and_illegal_is_ignored():
    wm = make()
    wm.update(frame(t=1.0, towers=[tower_obs(4, base="red", middle="blue", top="side")]))
    assert wm.state().towers[4].probs[tower_state_index((RED, BLUE), None)] == pytest.approx(1, abs=1e-3)
    wm.update(frame(t=2.0, towers=[tower_obs(4, middle="red")]))  # 无底层有中层：非法，不会让塔变矮
    tb = wm.state().towers[4]
    assert tb.probs[tower_state_index((RED, BLUE), None)] == pytest.approx(1, abs=1e-3)


def test_holding_follows_own_actions_and_self_view():
    wm = make()
    wm.update_self(info(t=8.0, finished=[ActionRecord(("pick", BLOCK), 6.5, 8.0, True)]))
    assert wm.state().me.holding.blocks.tolist() == [0, 1, 0]
    wm.update(frame(t=8.1, self_holding=Holding.known(0, False, False)))
    assert wm.state().me.holding.blocks.tolist() == [1, 0, 0]


def test_failed_action_and_other_actions_on_holding():
    wm = make()
    wm.update_self(info(t=8.0, finished=[ActionRecord(("pick", BLOCK), 6.5, 8.0, False),
                                         ActionRecord(("pick", TOP), 8.0, 9.5, True)]))
    h = wm.state().me.holding
    assert h.blocks.tolist() == [1, 0, 0] and h.top == 1
    wm.update_self(info(t=12.0, finished=[ActionRecord(("top", 4), 9.5, 12.0, True)]))
    assert wm.state().me.holding.top == 0


def test_supply_follows_tr_schedule_and_picks():
    wm = make()
    wm.update_self(info(t=CFG.tr_first_delivery + 0.1))
    assert wm.state().supply.blocks == 2
    wm.update_self(info(t=9.0, finished=[ActionRecord(("pick", BLOCK), 7.5, 9.0, True)]))
    assert wm.state().supply.blocks == 1
    s = wm.state().supply
    assert s.tr_blocks_left == CFG.blocks_per_team - 2 and s.next_delivery == 18.0
    wm.update_self(info(t=18.1))
    s = wm.state().supply
    assert s.blocks == 2 and s.tops == 1 and s.tr_tops_left == CFG.tops_per_team - 1


def test_tr_waits_when_capacity_full():
    wm = make()
    # 不取料：6 -> 8 -> 12 -> ... 容量 6 在第三批 (2,0)+(1,1)+(2,0) 之后满，下一批被挡
    wm.update_self(info(t=6.1))   # (2,0)
    wm.update_self(info(t=18.1))  # (1,1)
    wm.update_self(info(t=30.1))  # (2,0)，共 6
    s = wm.state().supply
    assert s.blocks + s.tops == 6
    wm.update_self(info(t=45.0))  # 下一批 (1,1) 放不下
    s = wm.state().supply
    assert s.blocks + s.tops == 6 and s.next_delivery <= 45.0
    wm.update_self(info(t=50.0, finished=[ActionRecord(("pick", BLOCK), 48.0, 49.0, True),
                                          ActionRecord(("pick", BLOCK), 49.0, 49.5, True)]))
    s = wm.state().supply
    assert s.blocks + s.tops == 6   # 取走 2 个后立刻补进 (1,1)
    assert s.next_delivery == 49.5 + CFG.tr_period


def test_transfer_observation_overrides_schedule():
    wm = make()
    wm.update_self(info(t=7.0))
    blocks = np.zeros(CFG.transfer_capacity + 1)
    blocks[0] = 1.0
    tops = blocks.copy()
    wm.update(frame(t=7.2, transfers=[TransferObs(RED, blocks, tops, 0.0)]))
    s = wm.state().supply
    assert s.blocks == 0 and abs(s.stock_age) < 1e-9
    wm.update_self(info(t=8.2))
    assert abs(wm.state().supply.stock_age - 1.0) < 1e-9


def test_stock_age_none_before_observation():
    assert make().state().supply.stock_age is None


def _full(site):
    return tower_obs(site, base="red", middle="red", top="red")


def observe_full(wm, t, *sites):
    for dt in (-0.2, -0.1, 0.):
        wm.update(frame(t=t + dt, towers=[_full(i) for i in sites]))


def test_unlock_and_stone_eta():
    wm = make()
    observe_full(wm, 20., OWN_SITE)
    assert wm.state().supply.unlocked == 0
    observe_full(wm, 21., PUBLIC_SITE)
    s = wm.state().supply
    assert s.unlocked == pytest.approx(1, abs=1e-3) and s.stone_eta == 21.0 + CFG.stone_fetch_time
    assert s.stone_ready == 0
    wm.update_self(info(t=21.0 + CFG.stone_fetch_time + 0.1))
    assert wm.state().supply.stone_ready == 1
    wm.update_self(info(t=40.0, finished=[ActionRecord(("pick_stone",), 37.0, 39.0, True)]))
    assert wm.state().supply.stone_ready == 0
    assert wm.state().me.holding.stone == 1


def test_unlock_delays_next_delivery():
    wm = make()
    wm.update_self(info(t=7.0))
    before = wm.state().supply.next_delivery
    observe_full(wm, 8., OWN_SITE, PUBLIC_SITE)
    assert wm.state().supply.next_delivery == before + CFG.stone_fetch_time


def test_pose_comes_from_sense_estimate_and_older_is_ignored():
    wm = make()
    wm.update_pose(Localization(2.0, 100.0, 200.0, 0.5, 2 * np.eye(3)))
    me = wm.state().me
    assert (me.x, me.y, me.yaw) == (100.0, 200.0, 0.5) and me.pose_cov[0, 0] == 2.0
    wm.update_pose(Localization(1.0, 0.0, 0.0, 0.0, np.eye(3)))
    assert wm.state().me.x == 100.0


def test_odometry_in_self_info_does_not_move_pose():
    wm = make()
    wm.update_self(info(t=1.0, odometry=Odometry(0.9, 1.0, 100.0, 0.0, 0.0)))
    assert wm.state().me.x == START[0]


def test_opponent_pick_best_legal_and_velocity():
    wm = make()
    cov = np.eye(2)
    good = MoverObs(0.0, -2500.0, cov, 1, 1.0, 0.9, None)       # 对方半场 L1
    wrong_side = MoverObs(0.0, 2500.0, cov, 1, 1.0, 0.99, None)  # 本方半场，不合法
    wm.update(frame(t=1.0, movers=[wrong_side, good]))
    o = wm.state().opponent
    assert o.visible and o.x == 0.0 and o.y == -2500.0 and o.last_seen == 1.0 and o.level == 1
    wm.update(frame(t=2.0, movers=[MoverObs(500.0, -2500.0, cov, 1, 1.0, 0.9, None)]))
    o = wm.state().opponent
    assert abs(o.vx - 500.0) < 1e-9 and o.vy == 0.0


def test_pedestal_and_score():
    wm = make()
    wm.update_self(info(t=7.0))  # 本方送达 2 块
    wm.update(frame(t=7.1, towers=[tower_obs(OWN_SITE, base="red")],
                    pedestal=PedestalObs(np.array([0.0, 1.0, 0.0]))))
    st = wm.state()
    assert st.pedestal.tolist() == [0, 1, 0]
    lv = SITES[OWN_SITE].level - 1
    expected = CFG.base_points[lv] + CFG.stone_points + CFG.carry_points * 2
    assert st.score[0] == pytest.approx(expected, abs=0.1)
    assert st.score[1] == pytest.approx(CFG.carry_points * 2, abs=0.1) and st.score_std < 1
    assert abs(st.t_remaining - (CFG.match_time - 7.1)) < 1e-9


def test_stone_observed_before_replica_eta_is_ready():
    wm = make()
    observe_full(wm, 20., OWN_SITE, PUBLIC_SITE)
    blocks = np.zeros(CFG.transfer_capacity + 1)
    blocks[0] = 1.0
    wm.update(frame(t=22.0, transfers=[TransferObs(RED, blocks, blocks.copy(), 1.0)]))
    s = wm.state().supply
    assert s.stone_ready == 1 and s.stone_eta is None
    # 早于预计时刻的"没有五色石"观测被忽略
    wm2 = make()
    observe_full(wm2, 20., OWN_SITE, PUBLIC_SITE)
    wm2.update(frame(t=22.0, transfers=[TransferObs(RED, blocks, blocks.copy(), 0.0)]))
    wm2.update_self(info(t=20.0 + CFG.stone_fetch_time + 0.1))
    assert wm2.state().supply.stone_ready == 1


def _mutables(obj, path="ws"):
    """WorldState 里所有可变对象 (路径, 对象)：数组、字典、列表与 dataclass 实例。"""
    if isinstance(obj, np.ndarray):
        yield path, obj
    elif isinstance(obj, (dict, list)):
        yield path, obj
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        for k, v in items:
            yield from _mutables(v, f"{path}[{k!r}]")
    elif isinstance(obj, tuple):
        for k, v in enumerate(obj):
            yield from _mutables(v, f"{path}[{k}]")
    elif dataclasses.is_dataclass(obj):
        yield path, obj
        for f in dataclasses.fields(obj):
            yield from _mutables(getattr(obj, f.name), f"{path}.{f.name}")


def _busy_model():
    from common.worldstate import MacroStatus
    wm = WorldModel(RED, CFG, START, opponent_start=(-1300.0, -2500.0))
    wm.update(frame(1.0, towers=[tower_obs(4, "red")],
                    movers=[MoverObs(1000.0, -2000.0, np.eye(2), 1, 700.0, 1.0,
                                     Holding.known(1, False, False))]))
    wm.update_pose(Localization(1.0, 100.0, 2000.0, 0.5, np.eye(3)))
    status = MacroStatus(3, 0, "running", 0.0, None)
    wm.update_self(SelfInfo(1.0, RED, None, 1, 0.0, 0, status, status, [],
                            {k: float(getattr(CFG, k)) for k in PERF_KEYS}))
    return wm


def test_states_share_no_mutable_objects():
    """两次 state() 之间、state() 与模型内部之间不共享任何可变对象（通用检查，新增字段自动覆盖）。"""
    wm = _busy_model()
    a, b = wm.state(), wm.state()
    ids_b = {id(o) for _, o in _mutables(b)}
    shared = [p for p, o in _mutables(a) if id(o) in ids_b]
    assert not shared, shared
    assert len(list(_mutables(a))) > 20


def test_mutating_returned_state_does_not_touch_model():
    wm = _busy_model()
    before = copy.deepcopy(wm.state())
    ws = wm.state()
    for _, o in _mutables(ws):
        if isinstance(o, np.ndarray) and o.dtype.kind == "f":
            o[...] = 7.0
        elif isinstance(o, dict):
            for k in o:
                o[k] = -1.0
        elif dataclasses.is_dataclass(o):
            for f in dataclasses.fields(o):
                if isinstance(getattr(o, f.name), (int, float, str)) and not isinstance(getattr(o, f.name), bool):
                    setattr(o, f.name, type(getattr(o, f.name))(9))
    after = wm.state()
    for (p, x), (_, y) in zip(_mutables(before), _mutables(after)):
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=p)
        elif isinstance(x, dict):
            assert x == y, p
        else:
            for f in dataclasses.fields(x):
                v, w = getattr(x, f.name), getattr(y, f.name)
                if not isinstance(v, (np.ndarray, dict, list, tuple)) and not dataclasses.is_dataclass(v):
                    assert v == w or (v != v and w != w), f"{p}.{f.name}"


def test_record_whose_effect_shows_after_frame_still_reduces_stock():
    """t_end 约定为效果首次出现在帧里的时刻：帧 T 之后到来 t_end = T + dt 的记录要扣库存；
    t_end <= T 的记录说明该帧已反映其效果，不再重复扣。"""
    dt = CFG.dt
    blocks = np.zeros(CFG.transfer_capacity + 1)
    blocks[2] = 1.0
    tops = np.zeros_like(blocks)
    tops[0] = 1.0
    wm = make()
    wm.update(frame(t=9.0, transfers=[TransferObs(RED, blocks, tops, 0.0)]))
    assert wm.state().supply.blocks == 2
    wm.update_self(info(t=9.0 + dt, finished=[ActionRecord(("pick", BLOCK), 7.5, 9.0 + dt, True)]))
    assert wm.state().supply.blocks == 1
    wm = make()
    wm.update(frame(t=9.0, transfers=[TransferObs(RED, blocks, tops, 0.0)]))
    wm.update_self(info(t=9.0, finished=[ActionRecord(("pick", BLOCK), 7.5, 9.0, True)]))
    assert wm.state().supply.blocks == 2
