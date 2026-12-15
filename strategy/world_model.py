"""WorldModel：把视觉给出的检测帧、本机位姿估计与本机信息整理成 WorldState（设计第 7 节）。

属于决策部分：对局面的判断在这里形成，策略网络只读它输出的 WorldState。本机定位属于视觉部分（sense.localizer），
这里只接收其估计结果。只依赖 common（与 numpy）。

- 塔位信念（7.2，strategy.towers）：15 个合法状态上的概率；预测只长高或翻转，转移概率由对手意图与到达时间给出，
  本机动作按动作日志直接确定；观测按各层类别概率与可见比例做贝叶斯更新。
- 本方补给（7.3）：复现 TR 送料表 − 本机取料，观测修正；观测与送料表屡次不符时降低送料表的权重。
  保护法则解锁为概率（按塔位信念计算、只增不减）。
- 对手跟踪（7.4，strategy.tracker）：常速卡尔曼滤波，按平台与半场规则关联运动物体，丢失后协方差增大直到"位置未知"。
- 事件推断（7.5）：对方颜色的塔层或塔顶出现 → 对手放块 / 放塔顶 / 翻转，手持物随之减少；
  对方传递区减少 → 取料，在 TR 不送料的时段增加 → 还料；对手停在目标旁的时长给出动作耗时样本。
- 意图（7.6 第 1 步，strategy.intent）：规则基线。

每类观测各自记录最近一次观测的时刻，比它更旧的观测不再覆盖。
"""
import dataclasses
import math

import numpy as np

from common.config import Config
from common.field import SITES, TRANSFER
from common.rules import BLOCK, TOP, next_batch
from common.worldstate import Holding, OpponentState, TowerBelief, WorldState, intent_index
from common.detections import FrameDetections, Localization, SelfInfo

from .intent import ETA_UNKNOWN, IntentModel
from .towers import KINDS, TRANSITIONS, TowerBeliefs, p_unlock, points_table
from .tracker import OpponentTracker
from .tactics import derive

VISIBLE_WINDOW = 0.25      # s，对手最近一次观测在此之内视为可见
T_EPS = 1e-6               # s，比较动作记录与观测时刻的容差（两者由不同的浮点累加得到）
FAIL_EVIDENCE = 0.1        # 本机建塔处动作失败：该动作可行的状态概率乘此系数
UNLOCK_LATCH = 0.5         # 解锁概率首次超过此值时，按此刻推算五色石送达时刻
EVENT_THRESHOLD = 0.5      # 对方颜色塔层 / 塔顶的期望增量超过此值才算一次事件
EVENT_POS_STD = 900.0      # mm，由事件推断出的对手位置的标准差
DWELL_SPEED = 150.0        # mm/s，低于此速度视为停在目标旁
DWELL_REACH = 1100.0       # mm，离目标在此距离内才算停在目标旁
TRUST_RATE = 0.5           # 送料表权重 ← (1 - 此值) × 权重 + 此值 × 观测到的实际送达比例
PICK_BLOCK_SHARE = 0.75    # 推测对手未被看到的取料时，取到地块（而非天空块）的概率
INTENT_PERIOD = 0.5        # s，意图分布的重算周期（推断出事件或重新看到对手时立即重算）


def _copy_holding(h):
    return Holding(np.array(h.blocks, dtype=float), h.top, h.stone)


def _copy_status(s):
    return None if s is None else dataclasses.replace(s)


def _expected_count(p):
    return float(np.dot(np.arange(len(p)), p))


def _shift_blocks(blocks, n):
    """手持地块分布整体加 n（可为负）；减少时按"确实拿着"条件化，越界的概率截到端点。"""
    out = np.zeros(3)
    if n < 0:
        keep = blocks[-n:]
        if keep.sum() < 1e-9:
            out[0] = 1.0
            return out
        out[:len(keep)] = keep / keep.sum()
        return out
    for k, p in enumerate(blocks):
        out[min(2, k + n)] += p
    return out


class WorldModel:
    def __init__(self, team: int, cfg: Config, start, opponent_start=None):
        self.team, self.opp, self.cfg = team, 1 - team, cfg
        x, y, yaw = start
        self._ws = WorldState.initial(team, cfg, x, y, yaw)
        self._t = 0.0
        self._pose_t = -math.inf
        # 本机手持物（计数重建）
        self._n_blocks, self._top, self._stone = 0, 0, 0
        self._holding_t = -math.inf
        self._seen_actions = set()
        # 塔位信念、基座
        self._towers = TowerBeliefs()
        for i, b in enumerate(self._ws.towers):
            b.probs = self._towers.probs[i]
        self._tower_t = [-math.inf] * len(SITES)
        self._tower_seen = [None] * len(SITES)
        self._points = points_table(cfg)
        self._pedestal_t = -math.inf
        # 本方补给（TR 复现）
        self._stock = {BLOCK: 0.0, TOP: 0.0}
        self._stock_t = -math.inf
        self._transfer_obs_t = None
        self._delivered = {BLOCK: 0.0, TOP: 0.0}
        self._batch_idx = 0
        self._blocked = False
        self._next_delivery = float(cfg.tr_first_delivery)
        self._trust = 1.0
        self._added = [0.0, 0.0]         # 上次观测本方传递区以来复现加入的 (名义数量, 按权重加入的数量)
        self._unlock_p = 0.0
        self._stone_eta = None
        self._stone_obs = None           # (时刻, 是否有五色石)
        self._stone_taken = False
        # 对手
        self._tracker = OpponentTracker(self.opp, cfg, opponent_start)
        self._intent_model = IntentModel(team, cfg)
        self._opp_holding = Holding.known(0, False, False)
        self._intent = np.zeros(len(self._ws.opponent.intent))
        self._intent[intent_index("other")] = 1.0
        self._eta = np.full(len(self._intent), np.nan)
        self._dur = np.ones(len(self._intent))
        self._confirmed = [self._towers.p_layers(i) for i in range(len(SITES))]   # 各塔位推断事件的基准
        self._opp_transfer = None        # 最近一次对方传递区观测 (t, 地块期望, 天空块期望, 五色石)
        self._opp_seen_delivered = {BLOCK: 0.0, TOP: 0.0}   # 目击的对方送达数下界
        self._opp_unlock_p = 0.0
        self._opp_stone_eta = None
        self._opp_stone_obs = None
        self._dwell = None               # [目标, 开始, 最近静止时刻, 事件耗时键, 事件次数]
        self._schedule = self._nominal_schedule()
        self._intent_t = -math.inf

    # ---------- 本机信息 ----------

    def update_pose(self, est: Localization) -> None:
        """视觉部分给出的本机位姿估计。"""
        if est.t >= self._pose_t:
            me = self._ws.me
            me.x, me.y, me.yaw = est.x, est.y, est.yaw
            me.pose_cov = np.array(est.cov, dtype=float)
            self._pose_t = est.t

    def update_self(self, info: SelfInfo) -> None:
        """本机信息（不经视觉）：动作日志、平台、云台、性能。里程计由视觉部分的定位使用，这里不读。"""
        me = self._ws.me
        me.level, me.gimbal, me.gaze = info.level, info.gimbal, info.gaze
        me.current, me.last = info.current, info.last
        me.perf = dict(info.perf)
        for rec in sorted(info.finished, key=lambda r: r.t_end):
            key = (rec.action, rec.t_start, rec.t_end)
            if key in self._seen_actions:
                continue
            self._seen_actions.add(key)
            self._advance(rec.t_end)
            self._apply_action(rec)
            if rec.ok:
                self._advance(rec.t_end)   # 腾出的空间让被容量挡住的批次在此刻送达
                self._check_unlock(rec.t_end)
        if info.stone_removed and info.t >= self._holding_t:
            self._stone = 0
            self._holding_t = info.t
        self._advance(info.t)

    def _apply_action(self, rec):
        kind = rec.action[0]
        if kind in ("place", "top", "flip"):
            self._apply_site_action(rec)
        if not rec.ok:
            return
        if rec.t_end > self._holding_t + T_EPS:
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
        if rec.t_end > self._stock_t + T_EPS:
            if kind == "pick":
                self._stock[rec.action[1]] = max(0.0, self._stock[rec.action[1]] - 1)
            elif kind == "return":
                self._stock[rec.action[1]] += 1
        if kind == "pick_stone":
            self._stone_taken = True
            self._stone_obs = None
            self._stone_eta = None
        if kind == "stone" and rec.t_end > self._pedestal_t + T_EPS:
            self._ws.pedestal = np.eye(3)[self.team + 1]
            self._pedestal_t = rec.t_end

    def _apply_site_action(self, rec):
        """本机建塔处动作：成功则状态确定地转移，失败则作为"该动作不可行"的软证据。

        同帧动作从观测前的信念转移一次，防止误检覆盖本机成功日志。
        """
        i = rec.action[1]
        if rec.t_end < self._tower_t[i] - T_EPS:
            return
        kind = {"place": "place_block", "top": "place_top", "flip": "flip"}[rec.action[0]]
        if rec.ok:
            self._towers.act(i, self.team, kind, same_frame=abs(rec.t_end - self._tower_t[i]) <= T_EPS)
            self._confirmed[i] = self._towers.p_layers(i)
        else:
            feasible, _ = TRANSITIONS[self.team][kind]
            self._towers.condition(i, feasible > 0, FAIL_EVIDENCE)

    # ---------- 视觉帧 ----------

    def update(self, det: FrameDetections) -> None:
        self._advance(det.t)
        for obs in det.towers:
            i = obs.site_id
            if det.t <= self._tower_t[i]:
                continue
            if self._towers.observe(i, obs):
                self._tower_t[i] = det.t
                self._tower_seen[i] = det.t
                self._infer_site_events(i, obs.visible, det.t)
        if det.pedestal is not None and det.t >= self._pedestal_t:
            self._ws.pedestal = np.array(det.pedestal.probs, dtype=float)
            self._pedestal_t = det.t
            if self._ws.pedestal[self.opp + 1] >= 0.5:
                self._opp_holding.stone = 0.0
        for obs in det.transfers:
            if obs.owner == self.team and det.t >= self._stock_t:
                self._observe_own_transfer(obs, det.t)
            elif obs.owner == self.opp:
                self._observe_opp_transfer(obs, det.t)
        if det.self_holding is not None and det.t >= self._holding_t:
            h = det.self_holding
            self._n_blocks = int(np.argmax(h.blocks))
            self._top, self._stone = int(h.top >= 0.5), int(h.stone >= 0.5)
            self._holding_t = det.t
        self._update_opponent(det)
        if det.towers or det.pedestal is not None:
            self._check_unlock(det.t)

    def track(self, det: FrameDetections) -> None:
        """只更新对手跟踪，供读真值的规则基线避让用。塔位、补给、意图与本机信息都不维护。"""
        tr = self._tracker
        tr.predict(det.t)
        self._t = det.t
        m = tr.associate(det.movers, det.t)
        if m is not None:
            tr.update(m, det.t)

    def _observe_own_transfer(self, obs, t):
        blocks, tops = _expected_count(obs.blocks), _expected_count(obs.tops)
        nominal, weighted = self._added
        if self._transfer_obs_t is not None and nominal > 0:
            # 实际送达比例 =（观测 − 不含本段送料的复现）/ 名义送料数；屡次偏低说明 TR 没按表送（如被卡住）
            base = self._stock[BLOCK] + self._stock[TOP] - weighted
            frac = min(1.0, max(0.0, (blocks + tops - base) / nominal))
            self._trust = (1 - TRUST_RATE) * self._trust + TRUST_RATE * frac
        self._added = [0.0, 0.0]
        self._stock = {BLOCK: blocks, TOP: tops}
        self._stock_t = t
        self._transfer_obs_t = t
        self._stone_obs = (t, obs.stone >= 0.5)

    # ---------- 对手：事件推断 ----------

    def _infer_site_events(self, i, visible, t):
        """看得见的层变成对方颜色，即推断为对手的动作。

        只露出一部分的层要几帧才看清，所以基准只在推断出事件时上移，逐帧的小增量才不会漏掉事件。
        没看到的层不参与：那里的概率变化只是预测。
        """
        before, now = self._confirmed[i], self._towers.p_layers(i)
        (opp0, mine0), (opp1, mine1) = (before[self.opp], before[self.team]), (now[self.opp], now[self.team])
        flipped = mine0[2] >= 0.5                  # 原来是本方塔顶 → 翻转
        new = [v > 0 and q - p > EVENT_THRESHOLD for v, p, q in zip(visible, opp0, opp1)]
        for k, v in enumerate(visible):
            if v > 0:
                opp0[k] = opp1[k] if new[k] else min(opp0[k], opp1[k])
                mine0[k] = mine1[k] if new[k] else max(mine0[k], mine1[k])
        n = new[0] + new[1]
        h = self._opp_holding
        if n > 0:
            h.blocks = _shift_blocks(h.blocks, -n)
            key = "place_middle_time" if self._towers.p_layers_at_least(i, 2) >= 0.5 and n == 1 else "place_base_time"
            self._on_event(("site", i), key, n, t)
        if new[2]:
            if flipped:
                self._on_event(("site", i), "flip_time", 1, t)
            else:                                  # 放塔顶，消耗一个天空块
                h.top = 0.0
                self._on_event(("site", i), "place_top_time", 1, t)

    def _observe_opp_transfer(self, obs, t):
        blocks, tops, stone = _expected_count(obs.blocks), _expected_count(obs.tops), obs.stone >= 0.5
        prev = self._opp_transfer
        if prev is not None and t > prev[0]:
            db, dt_ = self._scheduled_between(prev[0], t)
            picked_b = max(0.0, prev[1] + db - blocks)
            picked_t = max(0.0, prev[2] + dt_ - tops)
            returned_b = max(0.0, blocks - prev[1] - db)
            returned_t = max(0.0, tops - prev[2] - dt_)
            h = self._opp_holding
            nb = int(round(picked_b - returned_b))
            if nb:
                h.blocks = _shift_blocks(h.blocks, nb)
            if picked_t - returned_t >= 0.5:
                h.top = 1.0
            elif returned_t - picked_t >= 0.5:
                h.top = 0.0
            picks = int(round(picked_b + picked_t))
            if picks:
                self._on_event(("transfer",), "pick_time", picks, t)
            for item, now, before in ((BLOCK, blocks, prev[1]), (TOP, tops, prev[2])):
                seen = self._opp_seen_delivered[item]
                self._opp_seen_delivered[item] = max(now, seen + max(0.0, now - before))
            if prev[3] and not stone and self._ws.pedestal[0] >= 0.5:
                h.stone = 1.0                       # 五色石从对方传递区消失、基座还空着 → 对手接走了
        else:
            for item, now in ((BLOCK, blocks), (TOP, tops)):
                self._opp_seen_delivered[item] = max(self._opp_seen_delivered[item], now)
        if stone:
            self._opp_stone_obs = t
        self._opp_transfer = (t, blocks, tops, stone)

    def _on_event(self, target, key, count, t):
        """推断出的对手动作：记下以便估计动作耗时；跟踪丢失时把对手位置拉到事件地点。"""
        self._intent_t = -math.inf   # 手持物与塔位变了，下次推进时重算意图
        d = self._dwell
        if d is not None and d[0] == target:
            d[3], d[4] = key, d[4] + count
        if target[0] == "site":
            s = SITES[target[1]]
            self._tracker.soft_update(s.x, s.y, EVENT_POS_STD, t)
        else:
            self._tracker.soft_update(*TRANSFER[self.opp], EVENT_POS_STD, t)

    def _dwell_target(self, x, y):
        best, dist = None, DWELL_REACH
        for s in SITES:
            if s.owner == self.team:
                continue
            d = math.hypot(x - s.x, y - s.y)
            if d < dist:
                best, dist = ("site", s.id), d
        if math.hypot(x - TRANSFER[self.opp][0], y - TRANSFER[self.opp][1]) < dist:
            best = ("transfer",)
        return best

    def _track_dwell(self, t):
        """对手停在目标旁的时长：之后推断出该目标上的事件时，作为动作耗时样本。"""
        tr = self._tracker
        speed = math.hypot(tr.s[2], tr.s[3])
        target = self._dwell_target(tr.s[0], tr.s[1]) if speed < DWELL_SPEED else None
        d = self._dwell
        if d is not None and d[0] == target:
            d[2] = t
            return
        if d is not None and d[3] is not None and d[2] > d[1]:
            tr.perf.add_duration(d[3], (d[2] - d[1] + self.cfg.dt) / d[4])
        self._dwell = None if target is None else [target, t, t, None, 0]

    def _update_opponent(self, det):
        tr = self._tracker
        if det.t < (tr.last_seen if tr.last_seen is not None else -math.inf):
            return
        tr.predict(det.t)
        m = tr.associate(det.movers, det.t)
        if m is None:
            if self._dwell is not None and self._dwell[2] < det.t - 1.0:
                self._track_dwell(det.t)   # 久未看到：结束这次停留
            return
        if not self._visible(det.t):
            self._intent_t = -math.inf   # 重新看到对手，下次推进时重算意图
        tr.update(m, det.t)
        if m.holding is not None:          # 可见手持物只作补充证据
            h = self._opp_holding
            h.blocks = 0.5 * h.blocks + 0.5 * np.asarray(m.holding.blocks, dtype=float)
            h.top = 0.5 * h.top + 0.5 * float(m.holding.top)
            h.stone = 0.5 * h.stone + 0.5 * float(m.holding.stone)
        self._track_dwell(det.t)

    # ---------- 时间推进：TR 复现、塔位预测、对手意图 ----------

    def _advance(self, t):
        dt = t - self._t
        if dt > 0:
            rates = self._rates()
            self._predict_towers(dt, rates)
            self._predict_opp_holding(dt, rates)
            self._t = t
        self._replay_tr(t)    # 同一时刻也重试：取料腾出空间后，被容量挡住的批次在此刻送达
        if dt > 0:
            self._tracker.predict(t)
            if t - self._intent_t >= INTENT_PERIOD - 1e-9:
                self._update_intent()

    def _replay_tr(self, t):
        c = self.cfg
        while self._next_delivery <= t + 1e-9:
            batch = next_batch(c, {k: round(v) for k, v in self._delivered.items()}, self._batch_idx)
            if batch is None:
                self._next_delivery = math.inf
                return
            nb, nt, nxt = batch
            if self._stock[BLOCK] + self._stock[TOP] + self._trust * (nb + nt) > c.transfer_capacity + 1e-9:
                self._blocked = True   # 传递区放不下，TR 原地等待，每次更新重试
                return
            self._stock[BLOCK] += self._trust * nb
            self._stock[TOP] += self._trust * nt
            self._added[0] += nb + nt
            self._added[1] += self._trust * (nb + nt)
            self._delivered[BLOCK] += nb
            self._delivered[TOP] += nt
            self._batch_idx = nxt
            # 等待过则以当前时刻为实际送达时刻，否则按名义时刻
            td = t if self._blocked else self._next_delivery
            self._blocked = False
            self._next_delivery = td + c.tr_period

    def _visible(self, t):
        seen = self._tracker.last_seen
        return seen is not None and t - seen < VISIBLE_WINDOW

    def _rates(self):
        """对手在各意图上的完成速率（次 / s）：看得见时只有已到位的目标有速率，看不见时按到达时间摊开。"""
        eta, dur, intent = self._eta, self._dur, self._intent
        if self._visible(self._t):
            return np.where(eta <= 1e-6, intent / dur, 0.0)
        return intent / (np.where(np.isnan(eta), ETA_UNKNOWN, eta) + dur)

    def _predict_towers(self, dt, rates):
        n = len(SITES)
        rates = rates[:len(KINDS) * n]
        if not rates.any():
            return
        hazards = {k: 1.0 - np.exp(-rates[j * n:(j + 1) * n] * dt) for j, k in enumerate(KINDS)}
        self._towers.predict(self.opp, hazards)

    def _predict_opp_holding(self, dt, rates):
        """没看到的取料：按取料意图的速率推测手持物增加。"""
        p = 1.0 - math.exp(-rates[intent_index("pick")] * dt)
        if p <= 0:
            return
        h = self._opp_holding
        b = h.blocks
        pb, pt = p * PICK_BLOCK_SHARE, p * (1 - PICK_BLOCK_SHARE)
        room = 1.0 - h.stone
        moved0, moved1 = b[0] * pb * room, b[1] * pb * room * (1 - h.top)
        h.blocks = np.array([b[0] - moved0, b[1] + moved0 - moved1, b[2] + moved1])
        h.top += pt * room * (1 - h.top) * (b[0] + b[1])

    def _update_intent(self):
        tr, t = self._tracker, self._t
        self._intent_t = t
        pos = (tr.s[0], tr.s[1]) if tr.known else None
        vel = (tr.s[2], tr.s[3]) if tr.known else None
        stock = self._opp_stock_estimate(t)
        stone = self._opp_stone_ready(t)
        self._intent, self._eta, self._dur = self._intent_model(
            pos, vel, tr.level, tr.perf.value, self._opp_holding, self._towers.probs, self._ws.pedestal,
            min(1.0, stock), stone)

    # ---------- 对方补给（只用于意图与比分）----------

    def _nominal_schedule(self):
        """名义送料表 [(时刻, 地块数, 天空块数)]：忽略容量等待与五色石延后。"""
        c, d, idx, td, out = self.cfg, {BLOCK: 0, TOP: 0}, 0, float(self.cfg.tr_first_delivery), []
        while td <= c.match_time + 1e-9:
            batch = next_batch(c, d, idx)
            if batch is None:
                break
            nb, nt, idx = batch
            d[BLOCK] += nb
            d[TOP] += nt
            out.append((td, nb, nt))
            td += c.tr_period
        return out

    def _scheduled_between(self, t0, t1):
        nb = sum(b for td, b, _ in self._schedule if t0 < td <= t1 + 1e-9)
        nt = sum(k for td, _, k in self._schedule if t0 < td <= t1 + 1e-9)
        return nb, nt

    def _opp_stock_estimate(self, t):
        prev = self._opp_transfer
        if prev is None:
            nb, nt = self._scheduled_between(-math.inf, t)
            return float(nb + nt > 0)
        nb, nt = self._scheduled_between(prev[0], t)
        return prev[1] + prev[2] + nb + nt

    def _opp_stone_ready(self, t):
        if self._ws.pedestal[0] < 0.5 or self._opp_holding.stone >= 0.5:
            return 0.0
        if self._opp_stone_obs is not None and self._opp_transfer is not None and self._opp_transfer[3]:
            return 1.0
        if self._opp_stone_eta is not None and t >= self._opp_stone_eta:
            return self._opp_unlock_p
        return 0.0

    def _opp_delivered(self, t):
        nb, nt = self._scheduled_between(-math.inf, t)
        return max(nb, self._opp_seen_delivered[BLOCK]) + max(nt, self._opp_seen_delivered[TOP])

    # ---------- 保护法则 ----------

    def _check_unlock(self, t):
        # 保护法则一旦触发就永久生效。未经多帧确认的单次误检不能改变送料表。
        confirmed = self._towers.confirmed_top
        if confirmed.count(None) > len(SITES) - 2:
            return
        probs_full = tuple([p if confirmed[i] == team else 0. for i, p in enumerate(self._towers.p_top(team))]
                           for team in (self.team, self.opp))
        p = p_unlock(probs_full[0], self.team)
        if p > self._unlock_p:
            first = self._unlock_p < UNLOCK_LATCH <= p
            self._unlock_p = p
            if first and self._ws.pedestal[0] >= 0.5 and not self._stone_taken:
                self._stone_eta = t + self.cfg.stone_fetch_time
                self._next_delivery += self.cfg.stone_fetch_time
        q = p_unlock(probs_full[1], self.opp)
        if q > self._opp_unlock_p:
            if self._opp_unlock_p < UNLOCK_LATCH <= q:
                self._opp_stone_eta = t + self.cfg.stone_fetch_time
            self._opp_unlock_p = q

    # ---------- 输出 ----------

    def _score(self, t):
        """[本方, 对方] 期望分与分差的标准差（各塔位独立）。"""
        c, probs = self.cfg, self._towers.probs
        me, opp = self._points[self.team], self._points[self.opp]
        own = float((probs * me).sum())
        other = float((probs * opp).sum())
        diff = me - opp
        var = float(((probs * diff ** 2).sum(axis=1) - (probs * diff).sum(axis=1) ** 2).sum())
        ped = self._ws.pedestal
        own += c.stone_points * ped[self.team + 1]
        other += c.stone_points * ped[self.opp + 1]
        s = np.array([0.0, c.stone_points, -c.stone_points])
        s_me = s if self.team == 0 else s[[0, 2, 1]]
        var += float(ped @ s_me ** 2 - (ped @ s_me) ** 2)
        own += c.carry_points * sum(self._delivered.values())
        other += c.carry_points * self._opp_delivered(t)
        return np.array([own, other]), math.sqrt(max(var, 0.0))

    def _opponent_state(self, t):
        tr, perf = self._tracker, self._tracker.perf
        known = tr.known
        h = self._opp_holding
        return OpponentState(
            visible=self._visible(t), last_seen=tr.last_seen,
            x=float(tr.s[0]) if known else None, y=float(tr.s[1]) if known else None,
            pos_cov=tr.P[:2, :2].copy() if known else None,
            vx=float(tr.s[2]) if known else 0.0, vy=float(tr.s[3]) if known else 0.0,
            level=tr.level if known else None,
            holding=Holding(h.blocks.copy(), float(h.top), float(h.stone)),
            perf=dict(perf.value), perf_conf=perf.conf(),
            intent=self._intent.copy(), eta=self._eta.copy())

    def control_view(self):
        """每 tick 仅供执行器借用的实时视图。只刷新前提判断、避让和云台使用的字段。"""
        ws, tr, t = self._ws, self._tracker, self._t
        ws.t = t
        o = ws.opponent
        o.x, o.y, o.level = (tr.s[0], tr.s[1], tr.level) if tr.known else (None, None, None)
        o.visible, o.last_seen = self._visible(t), tr.last_seen
        h = ws.me.holding
        h.blocks[:] = 0
        h.blocks[self._n_blocks] = 1
        h.top, h.stone = self._top, self._stone
        self._supply(ws.supply)
        return ws

    def _supply(self, sp):
        ws, c, t = self._ws, self.cfg, self._t
        sp.blocks, sp.tops = self._stock[BLOCK], self._stock[TOP]
        sp.stock_age = None if self._transfer_obs_t is None else t - self._transfer_obs_t
        sp.tr_blocks_left = float(c.blocks_per_team - self._delivered[BLOCK])
        sp.tr_tops_left = float(c.tops_per_team - self._delivered[TOP])
        sp.next_delivery = self._next_delivery
        sp.unlocked = self._unlock_p
        ready, eta = 0.0, self._stone_eta
        obs = self._stone_obs
        if eta is not None and t >= eta - 1e-9:
            ready = 1.0
            if obs is not None and obs[0] >= eta:
                ready = float(obs[1])   # 晚于预计时刻的观测为准
            eta = None
        elif obs is not None and obs[1]:
            ready, eta = 1.0, None      # 看见了五色石就是到了，不管复现的预计时刻
        if ws.pedestal[0] < 0.5 or self._stone_taken:
            ready = 0.0
        sp.stone_eta, sp.stone_ready = eta, ready
        return sp

    def state(self) -> WorldState:
        ws, c, t = self._ws, self.cfg, self._t
        me = dataclasses.replace(ws.me, pose_cov=ws.me.pose_cov.copy(),
                                 holding=Holding.known(max(0, min(2, self._n_blocks)), bool(self._top),
                                                       bool(self._stone)),
                                 current=_copy_status(ws.me.current), last=_copy_status(ws.me.last),
                                 perf=dict(ws.me.perf))
        sp = self._supply(dataclasses.replace(ws.supply))
        towers = tuple(TowerBelief(self._towers.probs[i].copy(), self._tower_seen[i]) for i in range(len(SITES)))
        score, std = self._score(t)
        snapshot = dataclasses.replace(ws, t=t, t_remaining=max(0.0, c.match_time - t), me=me, supply=sp,
                                       opponent=self._opponent_state(t), towers=towers,
                                       pedestal=ws.pedestal.copy(), score=score, score_std=std)
        snapshot.tactics = derive(snapshot, c)
        return snapshot
