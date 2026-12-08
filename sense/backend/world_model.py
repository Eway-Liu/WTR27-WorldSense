"""阶段 1 简化后端：把逐帧检测与本机信息融合成 WorldState。

只依赖 common（与 numpy）。每个对象各自记录最近一次观测的时刻，只有不更旧的观测才覆盖。
"""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np

from common.config import Config
from common.field import SITES, legal
from common.rules import (BLOCK, TOP, TOWER_STATES, construction_scores, next_batch, protected,
                          tower_state_index)
from common.worldstate import Holding, TowerBelief, WorldState
from sense.detections import FrameDetections, SelfInfo
from sense.rig import CameraRig

ODOMETRY_TOLERANCE = 0.5   # s，里程计比已积分时刻早超过此值则丢弃
VISIBLE_WINDOW = 0.25      # s，对手最近一次观测在此之内视为可见


def _decode_tower(obs):
    """观测各层 argmax -> 状态下标；组合非法返回 None。"""
    base, middle = int(np.argmax(obs.base)), int(np.argmax(obs.middle))
    top = int(np.argmax(obs.top))
    if middle and not base:
        return None
    blocks = tuple(i - 1 for i in (base, middle) if i)
    top = top - 1 if top in (1, 2) else None   # 3 = 侧面朝上，按无塔顶处理
    try:
        return tower_state_index(blocks, top)
    except KeyError:
        return None


def _copy_holding(h):
    return Holding(np.array(h.blocks, dtype=float), h.top, h.stone)


def _copy_status(s):
    return None if s is None else dataclasses.replace(s)


def _copy_state(ws):
    """手写拷贝（比 deepcopy 快一个量级）：数组与可变字段都复制，返回值与模型内部状态互不影响。"""
    me, opp = ws.me, ws.opponent
    me = dataclasses.replace(me, pose_cov=me.pose_cov.copy(), holding=_copy_holding(me.holding),
                             current=_copy_status(me.current), last=_copy_status(me.last), perf=dict(me.perf))
    opp = dataclasses.replace(opp, pos_cov=None if opp.pos_cov is None else opp.pos_cov.copy(),
                              holding=_copy_holding(opp.holding), perf=dict(opp.perf),
                              perf_conf=dict(opp.perf_conf), intent=opp.intent.copy(), eta=opp.eta.copy())
    towers = tuple(TowerBelief(tb.probs.copy(), tb.last_seen) for tb in ws.towers)
    return dataclasses.replace(ws, me=me, supply=dataclasses.replace(ws.supply), opponent=opp, towers=towers,
                               pedestal=ws.pedestal.copy(), score=ws.score.copy())


def _expected_count(p):
    return float(np.dot(np.arange(len(p)), p))


class WorldModel:
    def __init__(self, team: int, cfg: Config, rig: CameraRig, start):
        self.team, self.cfg, self.rig = team, cfg, rig
        x, y, yaw = start
        self._ws = WorldState.initial(team, cfg, x, y, yaw)
        self._t = 0.0
        # 位姿
        self._pose_t = -math.inf
        self._odo_t1 = -math.inf
        # 手持物（计数重建）
        self._n_blocks, self._top, self._stone = 0, 0, 0
        self._holding_t = -math.inf
        self._seen_actions = set()
        # 塔位、基座、对手的观测时刻
        self._tower_t = [-math.inf] * len(SITES)
        self._pedestal_t = -math.inf
        self._opp_t = -math.inf
        self._opp_prev = None            # (t, x, y)
        # TR 复现
        self._stock = {BLOCK: 0.0, TOP: 0.0}
        self._stock_t = -math.inf
        self._transfer_obs_t = None
        self._delivered = {BLOCK: 0, TOP: 0}
        self._batch_idx = 0
        self._blocked = False
        self._next_delivery = float(cfg.tr_first_delivery)
        self._unlocked = False
        self._stone_eta = None
        self._stone_obs = None           # (时刻, 是否有五色石)
        self._stone_taken = False

    # ---------- 本机信息 ----------

    def update_self(self, info: SelfInfo) -> None:
        me = self._ws.me
        me.level, me.gimbal, me.gaze = info.level, info.gimbal, info.gaze
        me.current, me.last = info.current, info.last
        me.perf = dict(info.perf)
        odo = info.odometry
        if odo is not None and odo.t0 >= self._odo_t1 - ODOMETRY_TOLERANCE:
            # 与定位部分重叠时，只积分定位时刻之后的那一段（按时间线性折算）
            span = odo.t1 - odo.t0
            frac = 1.0 if span <= 0 else min(1.0, max(0.0, (odo.t1 - max(odo.t0, self._pose_t)) / span))
            if frac > 0:
                c, s = math.cos(me.yaw), math.sin(me.yaw)
                me.x += frac * (c * odo.dx - s * odo.dy)
                me.y += frac * (s * odo.dx + c * odo.dy)
                me.yaw += frac * odo.dyaw
            self._odo_t1 = max(self._odo_t1, odo.t1)
        for rec in sorted(info.finished, key=lambda r: r.t_end):
            key = (rec.action, rec.t_start, rec.t_end)
            if key in self._seen_actions:
                continue
            self._seen_actions.add(key)
            self._advance(rec.t_end)
            if rec.ok:
                self._apply_action(rec)
                self._advance(rec.t_end)   # 腾出的空间让被容量挡住的批次在此刻送达
        self._advance(info.t)

    def _apply_action(self, rec):
        kind = rec.action[0]
        if rec.t_end > self._holding_t:
            if kind == "pick":
                if rec.action[1] == BLOCK:
                    self._n_blocks += 1
                else:
                    self._top = 1
            elif kind in ("place", "discard"):
                self._n_blocks -= 1
            elif kind == "top":
                self._top = 0
            elif kind == "return":
                if rec.action[1] == BLOCK:
                    self._n_blocks -= 1
                else:
                    self._top = 0
            elif kind == "pick_stone":
                self._stone = 1
            elif kind == "stone":
                self._stone = 0
            self._n_blocks = max(0, min(2, self._n_blocks))
        if rec.t_end > self._stock_t:
            if kind == "pick":
                self._stock[rec.action[1]] = max(0.0, self._stock[rec.action[1]] - 1)
            elif kind == "return":
                self._stock[rec.action[1]] += 1
        if kind == "pick_stone":
            self._stone_taken = True
            self._stone_obs = None
            self._stone_eta = None

    # ---------- 视觉帧 ----------

    def update(self, det: FrameDetections) -> None:
        self._advance(det.t)
        me = self._ws.me
        loc = det.localization
        if loc is not None and loc.t >= max(self._pose_t, self._odo_t1):
            me.x, me.y, me.yaw = loc.x, loc.y, loc.yaw
            me.pose_cov = np.array(loc.cov, dtype=float)
            self._pose_t = loc.t
        for obs in det.towers:
            i = obs.site_id
            idx = _decode_tower(obs)
            if idx is None or det.t < self._tower_t[i]:
                continue
            tb = self._ws.towers[i]
            tb.probs = np.zeros_like(tb.probs)
            tb.probs[idx] = 1.0
            tb.last_seen = det.t
            self._tower_t[i] = det.t
        if det.pedestal is not None and det.t >= self._pedestal_t:
            self._ws.pedestal = np.array(det.pedestal.probs, dtype=float)
            self._pedestal_t = det.t
        for obs in det.transfers:
            if obs.owner == self.team and det.t >= self._stock_t:
                self._stock = {BLOCK: _expected_count(obs.blocks), TOP: _expected_count(obs.tops)}
                self._stock_t = det.t
                self._transfer_obs_t = det.t
                self._stone_obs = (det.t, obs.stone >= 0.5)
        if det.self_holding is not None and det.t >= self._holding_t:
            h = det.self_holding
            self._n_blocks = int(np.argmax(h.blocks))
            self._top, self._stone = int(h.top >= 0.5), int(h.stone >= 0.5)
            self._holding_t = det.t
        self._update_opponent(det)
        self._check_unlock(det.t)

    def _update_opponent(self, det):
        best = None
        for m in det.movers:
            if m.level >= 1 and legal(1 - self.team, m.level, m.x, m.y, self.cfg.robot_radius):
                if best is None or m.score > best.score:
                    best = m
        opp = self._ws.opponent
        if best is None or det.t < self._opp_t:
            return
        if self._opp_prev is not None and det.t > self._opp_prev[0]:
            dt = det.t - self._opp_prev[0]
            opp.vx, opp.vy = (best.x - self._opp_prev[1]) / dt, (best.y - self._opp_prev[2]) / dt
        self._opp_prev = (det.t, best.x, best.y)
        self._opp_t = det.t
        opp.last_seen, opp.x, opp.y = det.t, best.x, best.y
        opp.pos_cov, opp.level = np.array(best.cov, dtype=float), best.level
        if best.holding is not None:
            opp.holding = _copy_holding(best.holding)

    # ---------- 时间推进与 TR 复现 ----------

    def _advance(self, t):
        self._t = max(self._t, t)
        c = self.cfg
        while self._next_delivery <= t + 1e-9:
            batch = next_batch(c, self._delivered, self._batch_idx)
            if batch is None:
                self._next_delivery = math.inf
                return
            nb, nt, nxt = batch
            if self._stock[BLOCK] + self._stock[TOP] + nb + nt > c.transfer_capacity:
                self._blocked = True   # 传递区放不下，TR 原地等待，每次更新重试
                return
            self._stock[BLOCK] += nb
            self._stock[TOP] += nt
            self._delivered[BLOCK] += nb
            self._delivered[TOP] += nt
            self._batch_idx = nxt
            # 等待过则以当前时刻为实际送达时刻，否则按名义时刻
            td = t if self._blocked else self._next_delivery
            self._blocked = False
            self._next_delivery = td + c.tr_period

    def _argmax_towers(self):
        return [SimpleNamespace(blocks=TOWER_STATES[int(np.argmax(tb.probs))][0],
                                top=TOWER_STATES[int(np.argmax(tb.probs))][1])
                for tb in self._ws.towers]

    def _pedestal_owner(self):
        k = int(np.argmax(self._ws.pedestal))
        return None if k == 0 else k - 1

    def _check_unlock(self, t):
        if self._unlocked:
            return
        full = [i for i, tw in enumerate(self._argmax_towers()) if tw.top == self.team]
        if protected(full):
            self._unlocked = True
            if self._pedestal_owner() is None:
                self._stone_eta = t + self.cfg.stone_fetch_time
                self._next_delivery += self.cfg.stone_fetch_time

    # ---------- 输出 ----------

    def _opponent_delivered(self, t):
        """对方送达总数：假设同一送料表，忽略容量等待与五色石延后。"""
        c, d, idx, td = self.cfg, {BLOCK: 0, TOP: 0}, 0, float(self.cfg.tr_first_delivery)
        while td <= t + 1e-9:
            batch = next_batch(c, d, idx)
            if batch is None:
                break
            nb, nt, idx = batch
            d[BLOCK] += nb
            d[TOP] += nt
            td += c.tr_period
        return sum(d.values())

    def state(self) -> WorldState:
        ws = _copy_state(self._ws)
        c, t = self.cfg, self._t
        ws.t, ws.t_remaining = t, max(0.0, c.match_time - t)
        ws.me.holding = Holding.known(max(0, min(2, self._n_blocks)), bool(self._top),
                                      bool(self._stone))
        sp = ws.supply
        sp.blocks, sp.tops = self._stock[BLOCK], self._stock[TOP]
        sp.stock_age = None if self._transfer_obs_t is None else t - self._transfer_obs_t
        sp.tr_blocks_left = float(c.blocks_per_team - self._delivered[BLOCK])
        sp.tr_tops_left = float(c.tops_per_team - self._delivered[TOP])
        sp.next_delivery = self._next_delivery
        sp.unlocked = float(self._unlocked)
        ready, eta = 0.0, self._stone_eta
        obs = self._stone_obs
        if eta is not None and t >= eta - 1e-9:
            ready = 1.0
            if obs is not None and obs[0] >= eta:
                ready = float(obs[1])   # 晚于预计时刻的观测为准
            eta = None
        elif obs is not None and obs[1]:
            ready, eta = 1.0, None      # 看见了五色石就是到了，不管复现的预计时刻
        if self._pedestal_owner() is not None or self._stone_taken:
            ready = 0.0
        sp.stone_eta, sp.stone_ready = eta, ready
        opp = ws.opponent
        opp.visible = opp.last_seen is not None and t - opp.last_seen < VISIBLE_WINDOW
        scores = construction_scores(c, self._argmax_towers(), self._pedestal_owner())
        own = scores[self.team] + c.carry_points * sum(self._delivered.values())
        other = scores[1 - self.team] + c.carry_points * self._opponent_delivered(t)
        ws.score = np.array([own, other], dtype=float)
        ws.score_std = 0.0
        return ws
