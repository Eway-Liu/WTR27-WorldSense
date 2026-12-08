import math

import numpy as np

from common.config import Config, PERF_KEYS
from common.field import BLUE, RED, SITES
from common.rules import BLOCK, TOP, tower_state_index
from common.worldstate import Holding
from sense.backend.world_model import WorldModel
from sense.detections import (ActionRecord, FrameDetections, Localization, MoverObs, Odometry,
                              PedestalObs, SelfInfo, TowerObs, TransferObs)
from sense.rig import CameraRig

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
    return WorldModel(RED, CFG, CameraRig(), START)


def test_tower_takes_latest_observation():
    wm = make()
    wm.update(frame(t=1.0, towers=[tower_obs(4, base="blue")]))
    tb = wm.state().towers[4]
    assert tb.probs[tower_state_index((BLUE,), None)] == 1 and tb.last_seen == 1.0


def test_older_frame_does_not_overwrite_newer():
    wm = make()
    wm.update(frame(t=2.0, towers=[tower_obs(4, base="blue", middle="red")]))
    wm.update(frame(t=1.5, towers=[tower_obs(4, base="blue")]))
    assert wm.state().towers[4].probs[tower_state_index((BLUE, RED), None)] == 1


def test_unseen_tower_keeps_last_state():
    wm = make()
    wm.update(frame(t=1.0, towers=[tower_obs(4, base="red")]))
    wm.update(frame(t=2.0, towers=[tower_obs(3, base="blue")]))
    tb = wm.state().towers[4]
    assert tb.probs[tower_state_index((RED,), None)] == 1 and tb.last_seen == 1.0


def test_side_top_counts_as_no_top_and_illegal_is_ignored():
    wm = make()
    wm.update(frame(t=1.0, towers=[tower_obs(4, base="red", middle="blue", top="side")]))
    assert wm.state().towers[4].probs[tower_state_index((RED, BLUE), None)] == 1
    wm.update(frame(t=2.0, towers=[tower_obs(4, middle="red")]))  # 无底层有中层：非法
    tb = wm.state().towers[4]
    assert tb.probs[tower_state_index((RED, BLUE), None)] == 1 and tb.last_seen == 1.0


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


def test_unlock_and_stone_eta():
    wm = make()
    wm.update(frame(t=20.0, towers=[_full(OWN_SITE)]))
    assert wm.state().supply.unlocked == 0
    wm.update(frame(t=21.0, towers=[_full(PUBLIC_SITE)]))
    s = wm.state().supply
    assert s.unlocked == 1 and s.stone_eta == 21.0 + CFG.stone_fetch_time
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
    wm.update(frame(t=8.0, towers=[_full(OWN_SITE), _full(PUBLIC_SITE)]))
    assert wm.state().supply.next_delivery == before + CFG.stone_fetch_time


def test_pose_from_localization_then_odometry():
    wm = make()
    wm.update(frame(t=1.0, localization=Localization(1.0, 0.0, 0.0, 0.0, np.eye(3))))
    wm.update_self(info(t=1.1, odometry=Odometry(1.0, 1.1, 100.0, 0.0, 0.0)))
    assert abs(wm.state().me.x - 100.0) < 1e-9 and abs(wm.state().me.y) < 1e-9
    wm.update(frame(t=2.0, localization=Localization(2.0, 0.0, 0.0, math.pi / 2, np.eye(3))))
    wm.update_self(info(t=2.1, odometry=Odometry(2.0, 2.1, 100.0, 0.0, 0.1)))
    me = wm.state().me
    assert abs(me.y - 100.0) < 1e-9 and abs(me.yaw - (math.pi / 2 + 0.1)) < 1e-9


def test_late_odometry_is_dropped():
    wm = make()
    wm.update_self(info(t=5.0, odometry=Odometry(4.9, 5.0, 10.0, 0.0, 0.0)))
    x = wm.state().me.x
    wm.update_self(info(t=5.1, odometry=Odometry(4.0, 4.1, 100.0, 0.0, 0.0)))
    assert wm.state().me.x == x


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
    assert st.score[0] == expected
    assert st.score[1] == CFG.carry_points * 2 and st.score_std == 0
    assert abs(st.t_remaining - (CFG.match_time - 7.1)) < 1e-9


def test_stone_observed_before_replica_eta_is_ready():
    wm = make()
    wm.update(frame(t=20.0, towers=[_full(OWN_SITE), _full(PUBLIC_SITE)]))
    blocks = np.zeros(CFG.transfer_capacity + 1)
    blocks[0] = 1.0
    wm.update(frame(t=22.0, transfers=[TransferObs(RED, blocks, blocks.copy(), 1.0)]))
    s = wm.state().supply
    assert s.stone_ready == 1 and s.stone_eta is None
    # 早于预计时刻的"没有五色石"观测被忽略
    wm2 = make()
    wm2.update(frame(t=20.0, towers=[_full(OWN_SITE), _full(PUBLIC_SITE)]))
    wm2.update(frame(t=22.0, transfers=[TransferObs(RED, blocks, blocks.copy(), 0.0)]))
    wm2.update_self(info(t=20.0 + CFG.stone_fetch_time + 0.1))
    assert wm2.state().supply.stone_ready == 1


def test_partially_overlapping_odometry_is_scaled():
    wm = make()
    wm.update(frame(t=1.0, localization=Localization(1.0, 0.0, 0.0, 0.0, np.eye(3))))
    wm.update_self(info(t=1.2, odometry=Odometry(0.8, 1.2, 100.0, 0.0, 0.0)))
    assert abs(wm.state().me.x - 50.0) < 1e-9   # 只有 1.0~1.2 一半有效


def test_stale_localization_does_not_rewind_pose():
    wm = make()
    wm.update_self(info(t=2.0, odometry=Odometry(1.9, 2.0, 100.0, 0.0, 0.0)))
    x = wm.state().me.x
    wm.update(frame(t=2.0, localization=Localization(1.5, 0.0, 0.0, 0.0, np.eye(3))))
    assert wm.state().me.x == x


def test_returned_state_is_independent_of_model():
    wm = WorldModel(RED, CFG, CameraRig(), START)
    wm.update(frame(1.0, towers=[tower_obs(4, "red")],
                    movers=[MoverObs(1000.0, -2000.0, np.eye(2), 1, 700.0, 1.0,
                                     Holding.known(1, False, False))],
                    localization=Localization(1.0, 100.0, 2000.0, 0.5, np.eye(3))))
    from common.worldstate import MacroStatus
    status = MacroStatus(3, 0, "running", 0.0, None)
    wm.update_self(SelfInfo(1.0, RED, None, 1, 0.0, 0, status, None, [],
                            {k: float(getattr(CFG, k)) for k in PERF_KEYS}))
    ws = wm.state()
    ws.towers[4].probs[:] = 0
    ws.towers[4].last_seen = 99.0
    ws.me.pose_cov[:] = 7
    ws.me.perf["robot_speed"] = 1.0
    ws.me.current.status = "aborted"
    ws.opponent.holding.blocks[:] = 0
    ws.opponent.pos_cov[:] = 7
    ws.opponent.intent[:] = 0
    ws.opponent.perf_conf["robot_speed"] = 1.0
    ws.supply.blocks = 99.0
    ws.pedestal[:] = 0
    again = wm.state()
    assert again.towers[4].probs[tower_state_index((RED,), None)] == 1 and again.towers[4].last_seen == 1.0
    assert (again.me.pose_cov == np.eye(3)).all() and again.me.perf["robot_speed"] == CFG.robot_speed
    assert again.me.current.status == "running"
    assert again.opponent.holding.blocks[1] == 1 and (again.opponent.pos_cov == np.eye(2)).all()
    assert again.opponent.intent.sum() > 0 and again.opponent.perf_conf["robot_speed"] == 0.0
    assert again.supply.blocks == 0.0 and again.pedestal[0] == 1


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
