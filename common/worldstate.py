"""决策层看到的世界状态：自身、供给、对手、塔信念。纯数据结构，不依赖仿真与视觉。"""
from dataclasses import dataclass

import numpy as np

from .config import PERF_KEYS
from .field import SITES
from .rules import N_TOWER_STATES, TOWER_STATES

# 对手意图的下标顺序：先按类别、再按塔位排建塔处类意图（{放块、放塔顶、翻转} × 10 塔位，与高层动作编号一致），
# 其后依次为 {取料、还料、取五色石、放五色石、其他}。下标一律经 intent_index 计算。
INTENT_KINDS = ("place_block", "place_top", "flip")
INTENT_OTHERS = ("pick", "return", "pick_stone", "place_stone", "other")
FORECAST_SECONDS = 5.0
N_INTENTS = len(INTENT_KINDS) * len(SITES) + len(INTENT_OTHERS)


def intent_index(kind, site=None):
    """意图下标：建塔处类意图为 类别序号 * 塔位数 + site，其余为 3 * 塔位数 + 在 INTENT_OTHERS 中的序号。"""
    if kind in INTENT_KINDS:
        return INTENT_KINDS.index(kind) * len(SITES) + site
    return len(INTENT_KINDS) * len(SITES) + INTENT_OTHERS.index(kind)


@dataclass
class Holding:
    blocks: np.ndarray   # blocks[k] = 手持 k 个地块的概率
    top: float
    stone: float

    @classmethod
    def known(cls, n_blocks, top, stone):
        blocks = np.zeros(3)
        blocks[n_blocks] = 1.0
        return cls(blocks, float(top), float(stone))


@dataclass
class MacroStatus:
    macro: int
    gaze: int
    status: str          # "running" / "ok" / "failed" / "aborted"（前提失效） / "switched"（策略主动换动作）
    started: float
    ended: float | None


@dataclass
class SelfState:
    x: float
    y: float
    yaw: float
    pose_cov: np.ndarray   # 3x3
    level: int
    holding: Holding
    gimbal: float          # 相对车头的转角
    gaze: int
    current: MacroStatus | None
    last: MacroStatus | None
    perf: dict


@dataclass
class Supply:
    blocks: float
    tops: float
    stock_age: float | None
    tr_blocks_left: float
    tr_tops_left: float
    next_delivery: float
    unlocked: float
    stone_eta: float | None
    stone_ready: float


@dataclass
class OpponentState:
    visible: bool
    last_seen: float | None
    x: float | None
    y: float | None
    pos_cov: np.ndarray | None   # 2x2
    vx: float
    vy: float
    level: int | None
    holding: Holding
    perf: dict
    perf_conf: dict
    intent: np.ndarray           # N_INTENTS
    eta: np.ndarray              # N_INTENTS，未知为 nan


@dataclass
class TowerBelief:
    probs: np.ndarray            # N_TOWER_STATES，顺序见 rules.TOWER_STATES
    last_seen: float | None

    def p_open(self):
        """块数 < 2 且无塔顶的概率。"""
        return float(sum(p for p, (b, top) in zip(self.probs, TOWER_STATES)
                         if len(b) < 2 and top is None))

    def p_ready_for_top(self):
        """正好 2 块且无塔顶的概率。"""
        return float(sum(p for p, (b, top) in zip(self.probs, TOWER_STATES)
                         if len(b) == 2 and top is None))

    def p_top(self, team):
        """塔顶属于 team 的概率。"""
        return float(sum(p for p, (_, top) in zip(self.probs, TOWER_STATES) if top == team))


@dataclass
class Tactics:
    """按真实宏动作编号排列，时间单位为秒。对手 ETA 未知时差值为 NaN。"""
    arrival: np.ndarray
    eta_advantage: np.ndarray    # 对手到达时间减本方到达时间
    duration: np.ndarray
    finish_in: np.ndarray
    in_time: np.ndarray
    feasible: np.ndarray
    expected_gain: np.ndarray    # 考虑塔况和持物条件的即时分差增量
    unlock: np.ndarray           # 动作后满足保护法则的估计概率
    entropy: np.ndarray          # 各塔位归一化信息熵
    reliability: np.ndarray      # 各塔位置信度，随观测过期衰减
    progress: float              # 当前宏动作基于耗时的进度估计


@dataclass
class WorldState:
    t: float
    t_remaining: float
    team: int
    me: SelfState
    supply: Supply
    opponent: OpponentState
    towers: tuple            # 10 个 TowerBelief，按塔位 id 排序
    pedestal: np.ndarray     # 无 / 红 / 蓝
    score: np.ndarray        # [本方, 对方] 期望分
    score_std: float
    tactics: Tactics | None = None

    @classmethod
    def initial(cls, team, cfg, x, y, yaw):
        nominal = {k: float(getattr(cfg, k)) for k in PERF_KEYS}
        me = SelfState(x, y, yaw, np.zeros((3, 3)), 1, Holding.known(0, False, False),
                       0.0, 0, None, None, dict(nominal))
        supply = Supply(0.0, 0.0, None, float(cfg.blocks_per_team), float(cfg.tops_per_team),
                        float(cfg.tr_first_delivery), 0.0, None, 0.0)
        opp = OpponentState(False, None, None, None, None, 0.0, 0.0, None,
                            Holding.known(0, False, False), dict(nominal),
                            dict.fromkeys(PERF_KEYS, 0.0),
                            np.full(N_INTENTS, 1.0 / N_INTENTS), np.full(N_INTENTS, np.nan))
        towers = tuple(TowerBelief(np.eye(N_TOWER_STATES)[0].copy(), None) for _ in SITES)
        return cls(0.0, float(cfg.match_time), team, me, supply, opp, towers,
                   np.array([1.0, 0.0, 0.0]), np.zeros(2), 0.0)
