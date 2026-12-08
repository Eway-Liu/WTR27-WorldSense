"""塔位信念（设计 7.2）：每个塔位在 15 个合法状态上的概率。

- 预测：状态只会长高（加一层）或塔顶翻转，转移概率由调用方按"谁能在这段时间内到达并完成动作"给出。
- 更新：按检测器给的各层类别概率与可见比例做贝叶斯更新，可见比例 v 作为似然的幂（v = 0 不提供信息）。
只依赖 common 与 numpy。
"""
import math

import numpy as np

from common.field import SITES
from common.rules import N_TOWER_STATES, TOWER_STATES

KINDS = ("place_block", "place_top", "flip")   # 与 common.worldstate.INTENT_KINDS 一致
DETECT_FLOOR = 1e-6   # 检测概率的下限：单次误检不会把真实状态的概率压成 0
GROWTH_PRIOR = 0.05   # 观测前先验中"预测没覆盖到的长高 / 翻转"的比例，观测与预测矛盾时据此跟上观测
CONFIRM = 0.99        # 某状态的概率达到此值即确认：此后只保留它与它能长成的状态（塔不会变矮）


def _layer_classes():
    """每个状态的塔基、中段、塔顶类别（0 无 / 1 红 / 2 蓝）。"""
    base = np.array([b[0] + 1 if len(b) > 0 else 0 for b, _ in TOWER_STATES])
    middle = np.array([b[1] + 1 if len(b) > 1 else 0 for b, _ in TOWER_STATES])
    top = np.array([0 if t is None else t + 1 for _, t in TOWER_STATES])
    return base, middle, top


BASE_CLS, MIDDLE_CLS, TOP_CLS = _layer_classes()
N_LAYERS = np.array([len(b) for b, _ in TOWER_STATES])
_COLOR_COUNT = tuple(np.array([float(sum(1 for c in b if c == team)) for b, _ in TOWER_STATES]) for team in (0, 1))
_TOP_IS = tuple((TOP_CLS == team + 1).astype(float) for team in (0, 1))
_INDEX = {s: i for i, s in enumerate(TOWER_STATES)}


def transitions(team):
    """team 的三种建塔处动作 -> (可行掩码 [15], 转移矩阵 [15, 15])。不可行的状态保持不变。"""
    out = {}
    for kind in KINDS:
        feasible, move = np.zeros(N_TOWER_STATES), np.eye(N_TOWER_STATES)
        for i, (blocks, top) in enumerate(TOWER_STATES):
            if kind == "place_block" and len(blocks) < 2 and top is None:
                j = _INDEX[(blocks + (team,), None)]
            elif kind == "place_top" and len(blocks) == 2 and top is None:
                j = _INDEX[(blocks, team)]
            elif kind == "flip" and top == 1 - team:
                j = _INDEX[(blocks, team)]
            else:
                continue
            feasible[i] = 1.0
            move[i] = 0.0
            move[i, j] = 1.0
        out[kind] = (feasible, move)
    return out


TRANSITIONS = (transitions(0), transitions(1))


def _growth():
    """[15, 15] 行归一化：从每个状态经任意次长高 / 翻转（任一方）可达的其他状态，均匀分布。"""
    g = np.zeros((N_TOWER_STATES, N_TOWER_STATES))
    for i, (b0, t0) in enumerate(TOWER_STATES):
        for j, (b1, t1) in enumerate(TOWER_STATES):
            if i == j or b1[:len(b0)] != b0:
                continue
            if t0 is None or (b1 == b0 and t1 is not None):
                g[i, j] = 1.0
    return g / g.sum(axis=1, keepdims=True)


GROWTH = _growth()
UP = (GROWTH > 0) | np.eye(N_TOWER_STATES, dtype=bool)   # UP[i, j]：状态 j 等于 i 或可由 i 长成


def points_table(cfg):
    """[队伍, 塔位, 状态] -> 该队在该塔位此状态下的建塔得分。"""
    pts = np.zeros((2, len(SITES), N_TOWER_STATES))
    for s in SITES:
        lv = s.level - 1
        for k, (blocks, top) in enumerate(TOWER_STATES):
            for owner, points in zip(blocks, (cfg.base_points, cfg.middle_points)):
                pts[owner, s.id, k] += points[lv]
            if top is not None:
                pts[top, s.id, k] += cfg.top_points[lv]
    return pts


def _layer_lik(q, cls, v):
    q = np.asarray(q, dtype=float)
    q = (1 - DETECT_FLOOR) * q / max(q.sum(), 1e-12) + DETECT_FLOOR / len(q)
    return q[cls] ** v


def likelihood(obs):
    """一条 TowerObs 对 15 个状态的似然。塔顶"侧面朝上"按无塔顶（不计分）处理。"""
    v = [float(x) for x in obs.visible]
    top = np.asarray(obs.top, dtype=float)
    top3 = np.array([top[0] + (top[3] if len(top) > 3 else 0.0), top[1], top[2]])
    return (_layer_lik(obs.base, BASE_CLS, v[0]) * _layer_lik(obs.middle, MIDDLE_CLS, v[1])
            * _layer_lik(top3, TOP_CLS, v[2]))


def consistent(obs):
    """各层最可能的类别是否构成合法的塔（中段有块时塔基必须有块），不合法的检测整帧丢弃。"""
    base, middle = int(np.argmax(obs.base)), int(np.argmax(obs.middle))
    return not (middle and not base)


class TowerBeliefs:
    """10 个塔位的状态分布，probs[site, state]。"""

    def __init__(self):
        self.probs = np.zeros((len(SITES), N_TOWER_STATES))
        self.probs[:, 0] = 1.0   # 开局全空

    def act(self, site, team, kind):
        """team 在 site 确定完成了一次 kind 动作：按"动作可行"条件化后转移。"""
        feasible, move = TRANSITIONS[team][kind]
        row = self.probs[site] * feasible
        if row.sum() <= 1e-12:              # 信念认为不可行：先混入长高先验再条件化
            row = self._prior(site) * feasible
        if row.sum() <= 1e-12:              # 仍不可行（信念已确认的状态与动作矛盾）：只信动作
            row = feasible.copy()
        self._post(site, (row / row.sum()) @ move)

    def predict(self, team, hazards):
        """hazards[kind] 为长度 10 的数组：本段时间内 team 在各塔位完成该动作的概率。"""
        for kind in KINDS:
            p = hazards.get(kind)
            if p is None or not np.any(p):
                continue
            feasible, move = TRANSITIONS[team][kind]
            moved = self.probs * feasible * p[:, None]
            self.probs += moved @ move - moved

    def _prior(self, site):
        """观测前的先验：混入少量预测没覆盖到的长高 / 翻转。"""
        prior = self.probs[site]
        return (1 - GROWTH_PRIOR) * prior + GROWTH_PRIOR * prior @ GROWTH

    def _post(self, site, post):
        total = post.sum()
        post = post / total
        best = int(np.argmax(post))
        if post[best] >= CONFIRM:
            post = np.where(UP[best], post, 0.0)
            post /= post.sum()
        self.probs[site] = post

    def condition(self, site, mask, weight):
        """软证据：mask 内的状态概率乘 weight（如本机放块失败说明塔位多半不可放）。"""
        self._post(site, self._prior(site) * np.where(mask, weight, 1.0))

    def observe(self, site, obs):
        """贝叶斯更新；返回是否有可见的层。先验混入少量"任意长高 / 翻转"，状态仍只增不减。"""
        if max(obs.visible) <= 0 or not consistent(obs):
            return False
        lik = likelihood(obs)
        post = self._prior(site) * lik
        if post.sum() <= 0:    # 只在数值下溢时发生；正常情况下检测概率下限保证先验支持的状态不会被清零
            post = lik
        self._post(site, post)
        return True

    def p_layers_at_least(self, site, n):
        return float(self.probs[site][N_LAYERS >= n].sum())

    def expected_blocks(self, site, team):
        """塔位上 team 颜色地块数的期望。"""
        return float(self.probs[site] @ _COLOR_COUNT[team])

    def p_top(self, team):
        """各塔位塔顶属于 team 的概率（长度 10）。"""
        return self.probs @ _TOP_IS[team]


_PUBLIC = tuple(s.id for s in SITES if s.owner is None)
_OWN = tuple(tuple(s.id for s in SITES if s.owner == team) for team in (0, 1))


def p_unlock(p_full, team):
    """规则 3.6.1/3.6.2 的满足概率：至少两座 team 全塔且其中至少一座在公共建塔处；各塔位按独立处理。

    p_full[i] 为塔位 i 塔顶属于 team 的概率；对方专属建塔处不可能有 team 的全塔。
    P = P(公共全塔 ≥ 2) + P(公共全塔 = 1) · P(专属全塔 ≥ 1)。
    """
    a = [float(p_full[i]) for i in _PUBLIC]
    none = math.prod(1 - x for x in a)
    one = sum(x * math.prod(1 - y for j, y in enumerate(a) if j != i) for i, x in enumerate(a))
    own_any = 1 - math.prod(1 - float(p_full[i]) for i in _OWN[team])
    return max(0.0, 1 - none - one) + one * own_any
