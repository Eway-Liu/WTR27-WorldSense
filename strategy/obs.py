"""WorldState -> 网络观测向量与动作掩码。只读 WorldState，不碰仿真。

统一换算到"本方在西半场"的网络视角，红蓝双方共用同一个网络：蓝方的 Y（及朝向、速度）取反，
建塔处编号按东西镜像重排，塔与基座的颜色换成"本方 / 对方"。坐标按场地坐标系（mm，+X 正北、+Y 正西）。
东西镜像是对合映射，所以真实编号 -> 网络编号与网络编号 -> 真实编号用同一个 to_real / gaze_to_real。

布局以切片常量暴露（TIME、SELF、GAZE、CURRENT、LAST、SUPPLY、OPPONENT、INTENT、TOWERS、PEDESTAL、SCORE）。
"""
import math

import numpy as np

from common.config import PERF_KEYS
from common.field import BLUE, team_side
from common.rules import TOWER_STATES, tower_state_index
from common.worldstate import N_INTENTS
from .actions import MACRO_TIMEOUT, MIRROR, N_GAZES, N_MACROS, N_SITES, PLACE_BLOCK, gaze_to_real, to_real
from .mask import mask

OBS_VERSION = 5  # 观测的含义或顺序变了就加一，旧模型会拒绝加载

SPEED_SCALE, TIME_SCALE = 2000.0, 5.0  # 性能参数的归一化：速度 mm/s、动作耗时 s
POS_SCALE = 3000.0   # 位置的归一化（mm）
AGE_SCALE = 60.0     # "距上次看到 / 观测的时间"的归一化与上限（s）
SCORE_SCALE = 500.0
STATUSES = ("running", "ok", "failed", "aborted")

N_KINDS = 11                         # 高层动作的类别数（三类建塔处动作不分建塔处）
MACRO_DIM = N_KINDS + N_SITES        # 类别 one-hot + 目标建塔处 one-hot
MACRO_STATE_DIM = MACRO_DIM + len(STATUSES) + 1   # + 状态 one-hot + 距开始的时间
SELF_DIM = 5 + 5 + len(PERF_KEYS) + 2
SUPPLY_DIM = 11
OPP_DIM = 7 + 1 + 5 + 2 * len(PERF_KEYS)
TOWER_DIM = len(TOWER_STATES) + 1    # 15 个状态概率 + 距上次看到的时间


def _layout(*parts):
    out, i = [], 0
    for n in parts:
        out.append(slice(i, i + n))
        i += n
    return (*out, i)


(TIME, SELF, GAZE, CURRENT, LAST, SUPPLY, OPPONENT, INTENT, TOWERS, PEDESTAL, SCORE, OBS_DIM) = _layout(
    1, SELF_DIM, N_GAZES, MACRO_STATE_DIM, MACRO_STATE_DIM, SUPPLY_DIM, OPP_DIM, N_INTENTS,
    N_SITES * TOWER_DIM, 3, 4)

# 网络视角下标 -> 真实下标（红方为恒等）
_MACRO = tuple(np.array([to_real(t, m) for m in range(N_MACROS)]) for t in (0, 1))
_SITE = (np.arange(N_SITES), np.array(MIRROR))
_TOWER_STATE = tuple(np.array([tower_state_index(tuple(c ^ t for c in b), None if top is None else top ^ t)
                               for b, top in TOWER_STATES]) for t in (0, 1))
_PEDESTAL = (np.array([0, 1, 2]), np.array([0, 2, 1]))
# 意图顺序假定与高层动作一致：类别 k（放块 / 放塔顶 / 翻转）× 建塔处 i 为 k * N_SITES + i，其后 5 个与建塔处无关
assert N_INTENTS == 3 * N_SITES + 5
_INTENT = tuple(np.concatenate([(k * N_SITES + _SITE[t]) for k in range(3)] + [np.arange(3 * N_SITES, N_INTENTS)])
                for t in (0, 1))


def encode_mask(ws, cfg):
    """网络视角编号的动作掩码（长度 N_MACROS）。"""
    return mask(ws, cfg)[_MACRO[ws.team]]


def _age(t, seen):
    return 1.0 if seen is None else min(max(t - seen, 0.0), AGE_SCALE) / AGE_SCALE


def _perf(values):
    return [values[k] / (SPEED_SCALE if k == "robot_speed" else TIME_SCALE) for k in PERF_KEYS]


def _holding(h):
    return [*h.blocks, h.top, h.stone]


def _macro(team, st, t):
    """一个高层动作状态（MacroStatus 或 None）的编码：类别 + 网络视角目标 + 状态 + 距开始的时间。"""
    f = np.zeros(MACRO_STATE_DIM, dtype=np.float32)
    if st is None:
        return f
    m = to_real(team, st.macro)   # 真实编号 -> 网络编号
    if m < PLACE_BLOCK:
        f[m] = 1.0
    elif m >= PLACE_BLOCK + 3 * N_SITES:
        f[m - 3 * N_SITES + 3] = 1.0
    else:
        kind, i = divmod(m - PLACE_BLOCK, N_SITES)
        f[PLACE_BLOCK + kind] = 1.0
        f[N_KINDS + i] = 1.0
    f[MACRO_DIM + STATUSES.index(st.status)] = 1.0
    f[-1] = min(max(t - st.started, 0.0) / MACRO_TIMEOUT, 3.0)
    return f


def encode(ws, cfg):
    team, t, side = ws.team, ws.t, team_side(ws.team)
    me, sp, opp = ws.me, ws.supply, ws.opponent
    f = np.zeros(OBS_DIM, dtype=np.float32)
    f[TIME] = ws.t_remaining / cfg.match_time

    f[SELF] = [me.x / POS_SCALE, side * me.y / POS_SCALE, math.sin(side * me.yaw), math.cos(me.yaw),
               me.level == 2, *_holding(me.holding), *_perf(me.perf),
               math.sin(side * me.gimbal), math.cos(me.gimbal)]
    f[GAZE.start + gaze_to_real(team, me.gaze)] = 1.0
    f[CURRENT] = _macro(team, me.current, t)
    f[LAST] = _macro(team, me.last, t)

    cap = cfg.transfer_capacity
    f[SUPPLY] = [sp.blocks / cap, sp.tops / cap, sp.stock_age is not None,
                 1.0 if sp.stock_age is None else min(sp.stock_age, AGE_SCALE) / AGE_SCALE,
                 sp.tr_blocks_left / cfg.blocks_per_team, sp.tr_tops_left / cfg.tops_per_team,
                 min(max(sp.next_delivery - t, 0.0), 30.0) / 30.0, sp.unlocked,
                 sp.stone_eta is not None,
                 0.0 if sp.stone_eta is None else max(sp.stone_eta - t, 0.0) / cfg.stone_fetch_time,
                 sp.stone_ready]

    known = opp.x is not None
    f[OPPONENT] = [opp.visible, opp.last_seen is not None, _age(t, opp.last_seen),
                   opp.x / POS_SCALE if known else 0.0, side * opp.y / POS_SCALE if known else 0.0,
                   opp.vx / SPEED_SCALE, side * opp.vy / SPEED_SCALE,
                   opp.level == 2, *_holding(opp.holding), *_perf(opp.perf),
                   *(opp.perf_conf[k] for k in PERF_KEYS)]
    f[INTENT] = opp.intent[_INTENT[team]]

    # 开局各塔都空、为已知状态，从未看到的塔按"开局时刻看到"计时
    states = _TOWER_STATE[team]
    towers = np.zeros((N_SITES, TOWER_DIM), dtype=np.float32)
    for i, real in enumerate(_SITE[team]):
        tb = ws.towers[real]
        towers[i, :-1] = tb.probs[states]
        towers[i, -1] = _age(t, 0.0 if tb.last_seen is None else tb.last_seen)
    f[TOWERS] = towers.ravel()

    f[PEDESTAL] = ws.pedestal[_PEDESTAL[team]]
    own, other = ws.score
    f[SCORE] = [own / SCORE_SCALE, other / SCORE_SCALE, (own - other) / SCORE_SCALE, ws.score_std / SCORE_SCALE]
    return f
