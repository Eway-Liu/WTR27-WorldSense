"""手写规则策略：训练时的对手池成员，也是评估神经网络的基准。

每个策略是 f(sim, team) -> 高层动作编号。
"""
import math
import random

from .field import SITES, TRANSFER
from .pilot import (FLIP_TOP, N_MACROS, PICK_BLOCK, PICK_STONE, PICK_TOP, PLACE_BLOCK,
                    PLACE_STONE, PLACE_TOP, WAIT, valid)
from .sim import BLOCK, TOP


def _order(team, style):
    own = [s.id for s in SITES if s.owner == team]
    pub1 = [s.id for s in SITES if s.owner is None and s.level == 1]
    l2 = sorted((s.id for s in SITES if s.level == 2),
                key=lambda i: (SITES[i].x > 0) != (team == 1))  # 先用靠本方一侧的
    return own + pub1 + l2 if style == "home" else l2 + pub1 + own


class Greedy:
    """按固定的建塔处优先级贪心建塔。

    style: "home" 先建专属区；"l2" 先抢 L2；"flipper" 在 "l2" 基础上见到对方塔顶就翻。
    """

    def __init__(self, style="home"):
        self.style = style

    def __call__(self, sim, team):
        ok = lambda m: valid(sim, team, m)
        r = sim.robots[team]
        order = _order(team, self.style)
        if ok(PLACE_STONE):
            return PLACE_STONE
        if ok(PICK_STONE):
            return PICK_STONE
        if sim.stone_ready[team] and not r.stone:  # 先把手里的东西放掉再去接五色石
            pass
        elif len(r.items) < sim.cfg.carry_limit and (
                not r.items or math.hypot(r.x - TRANSFER[team][0], r.y - TRANSFER[team][1]) < 1.0):
            toppable = any(len(sim.towers[i].blocks) == 2 and sim.towers[i].top is None
                           for i in order)
            if ok(PICK_TOP) and (toppable or BLOCK in r.items or sim.transfer[team][BLOCK]):
                return PICK_TOP
            if ok(PICK_BLOCK):
                return PICK_BLOCK
        if self.style == "flipper":
            for i in order:
                if ok(FLIP_TOP + i):
                    return FLIP_TOP + i
        for i in order:
            if ok(PLACE_TOP + i):
                return PLACE_TOP + i
        if BLOCK in r.items:  # 优先补齐已有一块的塔
            for i in sorted(order, key=lambda i: len(sim.towers[i].blocks) != 1):
                if ok(PLACE_BLOCK + i):
                    return PLACE_BLOCK + i
        return WAIT


class Random:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def __call__(self, sim, team):
        return self.rng.choice([m for m in range(N_MACROS) if valid(sim, team, m)])


def make(name, seed=None):
    return Random(seed) if name == "random" else Greedy(name)


NAMES = ("home", "l2", "flipper", "random")
