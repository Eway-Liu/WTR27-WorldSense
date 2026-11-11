"""World State 的向量编码（完美真值）。

统一换算到"本方在西半场"的视角，红蓝双方共用同一个网络：蓝方的 x 取反，
建塔处编号按东西镜像重排。
"""
import numpy as np

from .field import BLUE, SITES
from .pilot import N_MACROS, N_SITES, PLACE_BLOCK, mask
from .sim import BLOCK, TOP

MIRROR = (2, 3, 0, 1, 4, 5, 8, 9, 6, 7)  # 东西镜像后的建塔处编号
OBS_DIM = 1 + 2 * 8 + N_SITES * 7 + 2 * 10 + 1


def to_real(team, m):
    """网络视角下的高层动作编号 -> 真实编号（红方不变）。"""
    if team != BLUE or not PLACE_BLOCK <= m < PLACE_BLOCK + 3 * N_SITES:
        return m
    kind, i = divmod(m - PLACE_BLOCK, N_SITES)
    return PLACE_BLOCK + kind * N_SITES + MIRROR[i]


_REAL = tuple(tuple(to_real(t, m) for m in range(N_MACROS)) for t in (0, 1))


def encode_mask(sim, team):
    real = mask(sim, team)
    return np.array([real[i] for i in _REAL[team]], dtype=bool)


def encode(sim, team):
    c, t = sim.cfg, sim.t
    sgn = -1.0 if team == BLUE else 1.0
    f = [(c.match_time - t) / c.match_time]
    for r in (sim.robots[team], sim.robots[1 - team]):
        f += [sgn * r.x / 3, r.y / 3, r.level == 2, r.items.count(BLOCK) / 2,
              TOP in r.items, r.stone, r.left / 5 if r.action else 0.0,
              (sim.perf[r.team] - 1) / 0.3]
    for i in range(N_SITES):
        tw = sim.towers[MIRROR[i] if team == BLUE else i]
        b = tw.blocks + [None, None]
        f += [len(tw.blocks) / 2, b[0] == team, b[0] == 1 - team, b[1] == team,
              b[1] == 1 - team, tw.top == team, tw.top == 1 - team]
    for k in (team, 1 - team):
        d, eta = sim.delivered[k], sim.stone_eta[k]
        f += [sim.transfer[k][BLOCK] / 6, sim.transfer[k][TOP] / 6,
              min(sim.next_delivery[k] - t, 30.0) / 30,
              (c.blocks_per_team - d[BLOCK]) / c.blocks_per_team,
              (c.tops_per_team - d[TOP]) / c.tops_per_team,
              sim.unlocked[k], sim.stone_ready[k], eta is not None,
              (eta - t) / c.stone_fetch_time if eta is not None else 0.0,
              sim.pedestal == k]
    s = sim.scores()
    f.append((s[team] - s[1 - team]) / 500)
    return np.array(f, dtype=np.float32)
