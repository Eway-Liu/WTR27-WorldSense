"""World State 的部分观测向量编码。

统一换算到"本方在西半场"的视角，红蓝双方共用同一个网络：蓝方的 Y 取反，
建塔处编号按东西镜像重排。坐标按场地坐标系（mm，+X 正北、+Y 正西）。
"""
import numpy as np

from .config import PERF_KEYS
from .field import BLUE, SITES, team_side
from .pilot import MACRO_TIMEOUT, N_MACROS, N_SITES, PLACE_BLOCK, macro_of, mask
from .sim import BLOCK, TOP, construction_scores

# 东西镜像（Y 取反）后的建塔处编号
MIRROR = tuple(next(j.id for j in SITES if (j.x, j.y) == (s.x, -s.y)) for s in SITES)
N_KINDS = 8                              # 高层动作的类别数（三类放置/翻转不分建塔处）
MACRO_DIM = N_KINDS + N_SITES            # 一个高层动作的编码：类别 one-hot + 目标建塔处 one-hot
ROBOT_DIM = 7 + len(PERF_KEYS)
OPP_ROBOT_DIM = ROBOT_DIM + 1 + len(PERF_KEYS)  # 可见性 + 每项性能置信度
TOWER_DIM = 8
SUPPLY_DIM = 9
PEDESTAL_DIM = 3
SCORE_DIM = 3
OBS_DIM = (1 + ROBOT_DIM + OPP_ROBOT_DIM + N_SITES * TOWER_DIM + SUPPLY_DIM
           + PEDESTAL_DIM + SCORE_DIM + 2 * (MACRO_DIM + 2))
OBS_VERSION = 4  # 观测的含义或顺序变了就加一，旧模型会拒绝加载

SPEED_SCALE, TIME_SCALE = 2000.0, 5.0  # 性能参数的归一化：速度 mm/s、动作耗时 s
POS_SCALE = 3000.0  # 位置的归一化（mm）


def to_real(team, m):
    """网络视角下的高层动作编号 -> 真实编号（红方不变）。"""
    if team != BLUE or not PLACE_BLOCK <= m < PLACE_BLOCK + 3 * N_SITES:
        return m
    kind, i = divmod(m - PLACE_BLOCK, N_SITES)
    return PLACE_BLOCK + kind * N_SITES + MIRROR[i]


_REAL = tuple(tuple(to_real(t, m) for m in range(N_MACROS)) for t in (0, 1))


def encode_mask(sim, team):
    real = mask(sim, team, sim.views[team])
    return np.array([real[i] for i in _REAL[team]], dtype=bool)


def _macro(team, m):
    """真实编号的高层动作 m 在 team 视角下的编码，m 为 None（没有或未知）时全 0。"""
    f = [0.0] * MACRO_DIM
    if m is None:
        return f
    if m < PLACE_BLOCK:
        f[m] = 1.0
    elif m >= PLACE_BLOCK + 3 * N_SITES:
        f[m - 3 * N_SITES + 3] = 1.0
    else:
        kind, i = divmod(m - PLACE_BLOCK, N_SITES)
        f[PLACE_BLOCK + kind] = 1.0
        f[N_KINDS + (MIRROR[i] if team == BLUE else i)] = 1.0
    return f


def _freshness(sim, seen_tick):
    if seen_tick is None:
        return 0.0
    return 2 ** (-(sim.tick - seen_tick) * sim.cfg.dt / sim.cfg.observation_half_life)


def _robot(team, x, y, level, items, stone, action_time):
    return [x / POS_SCALE, team_side(team) * y / POS_SCALE, level == 2, items.count(BLOCK) / 2, TOP in items, stone,
            action_time / TIME_SCALE]


def _perf(values):
    return [value / (SPEED_SCALE if key == "robot_speed" else TIME_SCALE)
            for key, value in zip(PERF_KEYS, values)]


def _estimated_scores(sim, team, view, tower_confidence, pedestal_confidence):
    c, opp = sim.cfg, 1 - team
    scores = construction_scores(c, view.towers, view.pedestal)
    scores[team] += c.carry_points * sum(sim.delivered[team].values())
    transport = c.carry_points * sum(view.delivered)
    scores[opp] += transport
    known = transport + c.stone_points * pedestal_confidence
    available = c.carry_points * (c.blocks_per_team + c.tops_per_team) + c.stone_points
    for site, confidence in zip(SITES, tower_confidence):
        if site.owner != team:
            level = site.level - 1
            maximum = c.base_points[level] + c.middle_points[level] + c.top_points[level]
            known += maximum * confidence
            available += maximum
    return [(scores[team] - scores[opp]) / 500, scores[opp] / 500, known / available if available else 0.0]


def encode(sim, team):
    c, t, r, view = sim.cfg, sim.t, sim.robots[team], sim.views[team]
    f = [(c.match_time - t) / c.match_time]
    f += _robot(team, r.x, r.y, r.level, r.items, r.stone, r.left if r.action else 0.0)
    f += _perf(sim.param(team, k) for k in PERF_KEYS)
    age = view.action_age(sim)
    visible = view.opponent is not None
    f += _robot(team, *view.opponent, age) if visible else [0.0] * 7
    f += _perf(view.perf[k] for k in PERF_KEYS) + [visible]
    f += [view.samples[k] / (view.samples[k] + 2) for k in PERF_KEYS]

    tower_confidence = [_freshness(sim, tower.seen_tick) for tower in view.towers]
    for i in range(N_SITES):
        site_id = MIRROR[i] if team == BLUE else i
        tw = view.towers[site_id]
        b = tw.blocks + (None, None)
        f += [len(tw.blocks) / 2, b[0] == team, b[0] == 1 - team, b[1] == team,
              b[1] == 1 - team, tw.top == team, tw.top == 1 - team, tower_confidence[site_id]]

    d, eta = sim.delivered[team], sim.stone_eta[team]
    f += [sim.transfer[team][BLOCK] / 6, sim.transfer[team][TOP] / 6,
          min(sim.next_delivery[team] - t, 30.0) / 30,
          (c.blocks_per_team - d[BLOCK]) / c.blocks_per_team,
          (c.tops_per_team - d[TOP]) / c.tops_per_team,
          sim.unlocked[team], sim.stone_ready[team], eta is not None,
          (eta - t) / c.stone_fetch_time if eta is not None else 0.0]
    pedestal_confidence = _freshness(sim, view.pedestal_tick)
    f += [view.pedestal == team, view.pedestal == 1 - team, pedestal_confidence]
    f += _estimated_scores(sim, team, view, tower_confidence, pedestal_confidence)
    # 可见的取放/翻转作为意图线索。动作年龄从第一次看见起算。
    intent = macro_of(view.action) if view.action is not None else None
    if intent is None:
        f += [0.0] * (MACRO_DIM + 2)
    else:
        f += _macro(team, intent) + [age / MACRO_TIMEOUT, 0.75]
    # 自己上一个高层动作、是否成功、距上次决策的时间
    last = sim.last_macro[team]
    f += _macro(team, last and last[0]) + [bool(last and last[1]),
                                           (t - (last[2] if last else 0.0)) / MACRO_TIMEOUT]
    return np.array(f, dtype=np.float32)
