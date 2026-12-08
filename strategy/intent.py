"""对手意图的规则基线（设计 7.6 第 1 步）。

对每个候选目标估计"得分率" = 目标价值 / (到达时间 + 动作耗时)，目标价值按对手手持物分布、塔位信念与规则分值计算，
不可行的目标价值为 0；再加上速度方向与目标方向夹角的余弦项，softmax 得到意图分布。只依赖 common 与 numpy。
"""
import math

import numpy as np

from common.field import PEDESTAL, SITES, TRANSFER
from common.worldstate import INTENT_KINDS, INTENT_OTHERS, N_INTENTS, intent_index

from .towers import N_LAYERS, TOP_CLS

PATH_FACTOR = 1.25     # 路径长度 / 直线距离
ETA_UNKNOWN = 5.0      # s，位置未知时假设的到达时间
PICK_VALUE = 30.0      # 取料本身不得分，按"之后放出去"的价值折算
RETURN_VALUE = 1.0
OTHER_RATE = 0.5       # 分 / s，"其他"（等待、绕行、被挡）的基准得分率
DIRECTION_GAIN = 1.0   # 速度方向项的权重（乘以 速度 / 最大速度）
RATE_FLOOR = 1e-3

N_SITES = len(SITES)
_SITE_XY = np.array([(s.x, s.y) for s in SITES])
_SITE_LEVEL = np.array([s.level for s in SITES])


def _points(cfg, key):
    return np.array([getattr(cfg, key)[s.level - 1] for s in SITES], dtype=float)


def targets(opp):
    """各意图的目标坐标与所需平台（None 不限），"其他"没有目标。"""
    pts, need = [None] * N_INTENTS, [None] * N_INTENTS
    for k in INTENT_KINDS:
        for s in SITES:
            j = intent_index(k, s.id)
            pts[j] = (s.x, s.y)
            # 塔基 / 中段可以从 L1 放进 L2 建塔处；塔顶、翻转要站在同一层
            need[j] = (1 if s.level == 1 else None) if k == "place_block" else s.level
    for k, p, lv in (("pick", TRANSFER[opp], 1), ("return", TRANSFER[opp], 1),
                     ("pick_stone", TRANSFER[opp], 1), ("place_stone", PEDESTAL, 2)):
        pts[intent_index(k)], need[intent_index(k)] = p, lv
    return pts, need


class IntentModel:
    def __init__(self, team, cfg):
        """team 为本方队伍，预测的是对方 1 - team 的意图。"""
        self.team, self.opp, self.cfg = team, 1 - team, cfg
        pts, need = targets(self.opp)
        self._has_target = np.array([p is not None for p in pts])
        self._xy = np.array([p if p is not None else (0.0, 0.0) for p in pts], dtype=float)
        self._need = np.array([0 if n is None else n for n in need])
        allowed = np.array([s.owner != team for s in SITES], dtype=float)   # 不能进本方专属建塔处
        self._allowed = allowed
        self._base, self._middle = _points(cfg, "base_points"), _points(cfg, "middle_points")
        self._top = _points(cfg, "top_points")

    def durations(self, perf, towers):
        """各意图的动作耗时（s）。"""
        d = np.ones(N_INTENTS)   # "其他"没有动作耗时，取 1 s 只为速率有意义
        p0 = towers[:, N_LAYERS == 0].sum(axis=1)
        p1 = towers[:, N_LAYERS == 1].sum(axis=1)
        place = (p0 * perf["place_base_time"] + p1 * perf["place_middle_time"]) / np.maximum(p0 + p1, 1e-9)
        place = np.where(p0 + p1 > 1e-9, place, perf["place_base_time"])
        n = N_SITES
        d[0:n], d[n:2 * n], d[2 * n:3 * n] = place, perf["place_top_time"], perf["flip_time"]
        for k, key in (("pick", "pick_time"), ("return", "return_time"), ("pick_stone", "stone_pick_time"),
                       ("place_stone", "stone_place_time")):
            d[intent_index(k)] = perf[key]
        return d

    def etas(self, pos, level, perf):
        """各意图的预计到达时间（s），位置未知或没有目标时为 nan。"""
        eta = np.full(N_INTENTS, np.nan)
        if pos is None:
            return eta
        dist = np.hypot(self._xy[:, 0] - pos[0], self._xy[:, 1] - pos[1])
        t = np.maximum(dist - self.cfg.reach, 0.0) * PATH_FACTOR / max(perf["robot_speed"], 1.0)
        if level is not None:
            t = t + np.where((self._need > 0) & (self._need != level), perf["climb_time"], 0.0)
        eta[self._has_target] = t[self._has_target]
        return eta

    def __call__(self, pos, vel, level, perf, holding, towers, pedestal, stock_avail, stone_avail):
        """返回 (意图分布, 到达时间)。towers 为 [10, 15] 的塔位信念（真实编号与颜色）。"""
        c, me, n = self.cfg, self.team, N_SITES
        hb = holding.blocks
        has_block = 1.0 - hb[0]
        free = (1.0 - holding.stone) * (hb[0] + hb[1] * (1.0 - holding.top))
        p0 = towers[:, N_LAYERS == 0].sum(axis=1)
        p1 = towers[:, (N_LAYERS == 1)].sum(axis=1)
        p2_open = towers[:, (N_LAYERS == 2) & (TOP_CLS == 0)].sum(axis=1)
        p_my_top = towers[:, TOP_CLS == me + 1].sum(axis=1)

        value = np.zeros(N_INTENTS)
        value[0:n] = (p0 * self._base + p1 * self._middle) * has_block * self._allowed
        value[n:2 * n] = self._top * p2_open * holding.top * self._allowed
        value[2 * n:3 * n] = 2 * self._top * p_my_top * free * self._allowed
        value[intent_index("pick")] = PICK_VALUE * free * stock_avail
        value[intent_index("return")] = RETURN_VALUE * min(1.0, has_block + holding.top)
        value[intent_index("pick_stone")] = (c.stone_points * stone_avail * hb[0] * (1 - holding.top)
                                             * (1 - holding.stone))
        value[intent_index("place_stone")] = c.stone_points * holding.stone * float(pedestal[0])

        eta = self.etas(pos, level, perf)
        dur = self.durations(perf, towers)
        rate = value / (np.where(np.isnan(eta), ETA_UNKNOWN, eta) + dur)
        rate[intent_index("other")] = OTHER_RATE
        score = np.log(rate + RATE_FLOOR)

        speed = 0.0 if vel is None else math.hypot(*vel)
        if pos is not None and speed > 1e-6:
            dx, dy = self._xy[:, 0] - pos[0], self._xy[:, 1] - pos[1]
            d = np.maximum(np.hypot(dx, dy), 1e-6)
            cos = (dx * vel[0] + dy * vel[1]) / (d * speed)
            gain = DIRECTION_GAIN * min(1.0, speed / max(perf["robot_speed"], 1.0))
            score = score + np.where(self._has_target, gain * cos, 0.0)
        score -= score.max()
        p = np.exp(score)
        p[:3 * n] *= np.tile(self._allowed, 3)   # 对方专属建塔处以外（本方专属）的动作概率为 0
        return p / p.sum(), eta, dur


assert INTENT_OTHERS[-1] == "other"
