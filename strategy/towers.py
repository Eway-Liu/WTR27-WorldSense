"""塔位信念（设计 7.2）：每个塔位在 15 个合法状态上的概率。

- 预测：物理状态只会长高或塔顶翻转；多帧强冲突可纠正过去的视觉误判。
- 更新：按检测器给的各层类别概率与可见比例做贝叶斯更新，可见比例 v 作为似然的幂（v = 0 不提供信息）。
只依赖 common 与 numpy。
"""
import math
from functools import lru_cache

import numpy as np

from common.field import SITES
from common.rules import N_TOWER_STATES, TOWER_STATES

KINDS = ("place_block", "place_top", "flip")   # 与 common.worldstate.INTENT_KINDS 一致
DETECT_FLOOR = 1e-6   # 检测概率的下限：单次误检不会把真实状态的概率压成 0
GROWTH_PRIOR = 0.05   # 观测前先验中"预测没覆盖到的长高 / 翻转"的比例，观测与预测矛盾时据此跟上观测
CONFIRM = 0.99
CONFIRM_FRAMES = 3
RECOVERY_PRIOR = 1e-7
CONFLICT_FRAMES = 4


def _layer_classes():
    """每个状态的塔基、中段、塔顶类别（0 无 / 1 红 / 2 蓝）。"""
    base = np.array([b[0] + 1 if len(b) > 0 else 0 for b, _ in TOWER_STATES])
    middle = np.array([b[1] + 1 if len(b) > 1 else 0 for b, _ in TOWER_STATES])
    top = np.array([0 if t is None else t + 1 for _, t in TOWER_STATES])
    return base, middle, top


BASE_CLS, MIDDLE_CLS, TOP_CLS = _layer_classes()
N_LAYERS = np.array([len(b) for b, _ in TOWER_STATES])
_LAYER_IS = np.array([[cls == team + 1 for cls in (BASE_CLS, MIDDLE_CLS, TOP_CLS)] for team in (0, 1)], dtype=float)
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


def _growth_by_layer():
    """[3, 15, 15]：GROWTH 按变化涉及的最高一层（塔基 / 中段 / 塔顶）拆开，三份之和等于 GROWTH。"""
    changed = np.array([cls[:, None] != cls[None, :] for cls in (BASE_CLS, MIDDLE_CLS, TOP_CLS)])
    highest = np.where(changed[2], 2, np.where(changed[1], 1, 0))
    return np.array([GROWTH * (highest == k) for k in range(3)])


GROWTH_BY_LAYER = _growth_by_layer()


@lru_cache(maxsize=512)
def _catch_up(visible):
    """观测前混入的转移矩阵。塔只会向上长，变化是否被看到取决于变到的最高层：

    按该层可见比例加权，没看到的层保留原有判断，不会因为反复看到塔基而变得不确定。
    """
    g = GROWTH_PRIOR * np.tensordot(np.array(visible, dtype=float), GROWTH_BY_LAYER, axes=1)
    return g + np.diag(1 - g.sum(axis=1))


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


@lru_cache(maxsize=128)
def _evidence(visible, base, middle, top):
    """离散代理前端会大量重复完全相同的观测，缓存似然与一致性判断。"""
    if visible[0] > 0 and visible[1] > 0 and np.argmax(middle) and not np.argmax(base):
        return None
    top3 = (top[0] + (top[3] if len(top) > 3 else 0.), top[1], top[2])
    lik = (_layer_lik(base, BASE_CLS, visible[0]) * _layer_lik(middle, MIDDLE_CLS, visible[1])
           * _layer_lik(top3, TOP_CLS, visible[2]))
    best = int(lik.argmax())
    return lik, best, min(visible) >= 0.75 and lik[best] >= CONFIRM * lik.sum()


class TowerBeliefs:
    """10 个塔位的状态分布，probs[site, state]。"""

    def __init__(self):
        self.probs = np.zeros((len(SITES), N_TOWER_STATES))
        self.probs[:, 0] = 1.0   # 开局全空
        n = len(SITES)
        self.locked = [None] * n
        self._candidate = [None] * n
        self._streak = [0] * n
        self._action_support = np.ones_like(self.probs, dtype=bool)
        self.before = self.probs.copy()
        self.confirmed_top = [None] * n

    def act(self, site, team, kind, same_frame=False):
        """team 在 site 确定完成了一次 kind 动作：按"动作可行"条件化后转移。"""
        feasible, move = TRANSITIONS[team][kind]
        # 同帧图像可能已包含动作结果，从观测前的分布只转移一次。
        origin = self.before[site] if same_frame else self.probs[site]
        row = origin * feasible
        if row.sum() <= 1e-12:              # 信念认为不可行：先混入长高先验再条件化
            row = (origin @ GROWTH) * feasible
        if row.sum() <= 1e-12:              # 仍不可行（信念已确认的状态与动作矛盾）：只信动作
            row = feasible.copy()
        result = (row / row.sum()) @ move
        if same_frame:
            combined = result * self.probs[site]
            if combined.sum() > 1e-4:
                result = combined / combined.sum()
        # 日志只保证动作造成的事实。未知的下层颜色仍可纠正，塔顶仍可翻转。
        possible = (self._action_support[site] * feasible) @ move > 0
        if not possible.any():
            possible = feasible @ move > 0
        self._action_support[site] = UP[possible].any(axis=0)
        self.locked[site] = self._candidate[site] = None
        self._streak[site] = 0
        self._post(site, result)
        if kind in ("place_top", "flip"):
            self.confirmed_top[site] = team

    def predict(self, team, hazards):
        """hazards[kind] 为长度 10 的数组：本段时间内 team 在各塔位完成该动作的概率。"""
        for kind in KINDS:
            p = hazards.get(kind)
            if p is None or not np.any(p):
                continue
            feasible, move = TRANSITIONS[team][kind]
            moved = self.probs * feasible * p[:, None]
            self.probs += moved @ move - moved

    def _prior(self, site, visible=(1, 1, 1)):
        """观测前的先验：混入少量预测没覆盖到的长高 / 翻转，只涉及看得见的层。"""
        return self.probs[site] @ _catch_up(visible)

    def _post(self, site, post):
        post = post * self._action_support[site]
        total = post.sum()
        if total > 0:
            self.probs[site] = post / total

    def condition(self, site, mask, weight):
        """软证据：mask 内的状态概率乘 weight（如本机放块失败说明塔位多半不可放）。"""
        self._post(site, self._prior(site) * np.where(mask, weight, 1.0))

    def observe(self, site, obs):
        """区分可撤回的视觉判断和动作日志约束。"""
        if max(obs.visible) <= 0:
            return False
        evidence = _evidence(tuple(obs.visible), tuple(obs.base), tuple(obs.middle), tuple(obs.top))
        if evidence is None:
            return False
        prior = self.probs[site]
        self.before[site] = prior
        lik, best, strong = evidence
        candidate = best if strong else None
        if candidate != self._candidate[site]:
            self._candidate[site], self._streak[site] = candidate, 0
        self._streak[site] += int(strong)
        locked = self.locked[site]
        reference = locked if locked is not None else int(prior.argmax())
        if strong and not UP[reference, best]:
            # 单次冲突不推翻已有判断。未锁定时两帧即可恢复，锁定后要求更强证据。
            needed = CONFLICT_FRAMES if locked is not None else 2
            if self._streak[site] < needed or not self._action_support[site, best]:
                return True
            self.locked[site] = None
            self._post(site, lik)
        else:
            proposal = self._prior(site, tuple(obs.visible))
            if locked is not None:
                proposal *= UP[locked]
            # 小概率保留与当前图像假设不一致的状态，不突破本机日志约束。
            post = proposal * lik
            if post.sum() > 0:
                post += RECOVERY_PRIOR * post.sum() / N_TOWER_STATES
            self._post(site, post)
        if strong and self._streak[site] >= CONFIRM_FRAMES and self.probs[site, best] >= CONFIRM:
            self.locked[site] = best
            self.confirmed_top[site] = TOWER_STATES[best][1]
        return True

    def p_layers_at_least(self, site, n):
        return float(self.probs[site][N_LAYERS >= n].sum())

    def p_layers(self, site):
        """[队伍][塔基, 中段, 塔顶]：该塔位各层属于该队的概率。"""
        return (_LAYER_IS @ self.probs[site]).tolist()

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
    none, one = 1., 0.
    for i in _PUBLIC:
        x = float(p_full[i])
        one = one * (1 - x) + none * x
        none *= 1 - x
    own_any = 1 - math.prod(1 - float(p_full[i]) for i in _OWN[team])
    return max(0.0, 1 - none - one) + one * own_any
