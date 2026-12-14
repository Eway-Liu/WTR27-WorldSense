"""从 WorldState 快照推导战术特征。时间为近似值，不用它硬屏蔽动作。"""
from functools import lru_cache
import math

import numpy as np

from common.field import SITES
from common.worldstate import Tactics, intent_index
from .actions import (DISCARD_BLOCK, FLIP_TOP, N_MACROS, N_SITES, PICK_BLOCK, PICK_STONE,
                      PICK_TOP, PLACE_BLOCK, PLACE_STONE, PLACE_TOP, RETURN_BLOCK, RETURN_TOP, WAIT)
from .intent import IntentModel
from .mask import feasibility
from .towers import N_LAYERS, TOP_CLS, p_unlock

# 本方取还料与对方分别在各自传递区。ETA 差只比较同一座塔或中央基座。
_TARGET = np.array([intent_index("other"), intent_index("pick"), intent_index("pick"),
                    *range(3 * N_SITES), intent_index("pick_stone"), intent_index("place_stone"),
                    intent_index("other"), intent_index("return"), intent_index("return")])


@lru_cache(maxsize=16)
def _geometry(team, cfg):
    # IntentModel 的构造参数是观察方，目标几何属于另一方。
    return IntentModel(1 - team, cfg)


def derive(ws, cfg):
    me, team = ws.me, ws.team
    geom = _geometry(team, cfg)
    probs = np.stack([b.probs for b in ws.towers])
    arrival = geom.etas((me.x, me.y), me.level, me.perf)[_TARGET]
    arrival[[WAIT, DISCARD_BLOCK]] = 0
    advantage = ws.opponent.eta[_TARGET] - arrival
    advantage[[WAIT, PICK_BLOCK, PICK_TOP, PICK_STONE, RETURN_BLOCK, RETURN_TOP, DISCARD_BLOCK]] = np.nan
    duration = geom.durations(me.perf, probs)[_TARGET]
    duration[WAIT], duration[DISCARD_BLOCK] = 1., cfg.discard_pause_time
    finish = arrival + duration
    current = me.current
    progress = 0.
    if current is not None and current.status == "running":
        elapsed = max(0., ws.t - current.started)
        progress = elapsed / max(elapsed + finish[current.macro], 1e-6)

    feasible = np.array([feasibility(ws, m, cfg) for m in range(N_MACROS)])
    gain = np.zeros(N_MACROS)
    gain[PLACE_STONE] = cfg.stone_points
    full = probs[:, TOP_CLS == team + 1].sum(axis=1)
    unlock = np.full(N_MACROS, float(ws.supply.unlocked))
    for s in SITES:
        i, lv = s.id, s.level - 1
        p0, p1 = probs[i, 0], probs[i, 1] + probs[i, 2]
        gain[PLACE_BLOCK + i] = (p0 * cfg.base_points[lv] + p1 * cfg.middle_points[lv]) / max(p0 + p1, 1e-9)
        gain[PLACE_TOP + i] = cfg.top_points[lv]
        gain[FLIP_TOP + i] = 2 * cfg.top_points[lv]
        if s.owner in (team, None) and ws.supply.unlocked < 1:
            after = full.copy()
            after[i] = 1
            chance = max(0., p_unlock(after, team) - ws.supply.unlocked)
            for m in (PLACE_TOP + i, FLIP_TOP + i):
                unlock[m] += feasible[m] * chance

    entropy = -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=1) / math.log(len(N_LAYERS))
    age = np.array([max(ws.t - (b.last_seen or 0.), 0.) for b in ws.towers])
    reliability = probs.max(axis=1) * np.exp(-age / 30.)
    return Tactics(arrival, advantage, duration, finish, finish <= ws.t_remaining,
                   feasible, gain * feasible, unlock.clip(0., 1.), entropy, reliability, progress)
