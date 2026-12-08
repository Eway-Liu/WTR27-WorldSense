"""手写规则策略：训练时的对手池成员，也是评估神经网络的基准。

每个策略是 f(sim, team) -> 高层动作编号，直接读仿真真值，带属性 uses_truth = True
（对局循环据此把它包装成 Decision(m, GAZE_AUTO)，并按真值判断动作前提是否失效）。
"""
import math
import random

from common.field import SITES, TRANSFER, team_side
from common.rules import BLOCK, TOP
from strategy.actions import (DISCARD_BLOCK, FLIP_TOP, PICK_BLOCK, PICK_STONE, PICK_TOP, PLACE_BLOCK,
                              PLACE_STONE, PLACE_TOP, WAIT)

from .pilot import truth_valid


def _order(team, style):
    # 组内按几何排序（先北后南），不依赖塔位编号，红蓝双方的顺序互为镜像
    north = lambda s: -s.x
    own = [s.id for s in sorted(SITES, key=north) if s.owner == team]
    pub1 = [s.id for s in sorted(SITES, key=north) if s.owner is None and s.level == 1]
    l2 = [s.id for s in sorted(SITES, key=lambda s: (s.y * team_side(team) <= 0, -s.x))  # 先用靠本方一侧的
          if s.level == 2]
    return own + pub1 + l2 if style == "home" else l2 + pub1 + own


class Greedy:
    """按固定的建塔处优先级贪心建塔。

    style: "home" 先建专属区；"l2" 先抢 L2；"flipper" 在 "l2" 基础上见到对方塔顶就翻。
    """

    uses_truth = True

    def __init__(self, style="home"):
        self.style = style

    def __call__(self, sim, team):
        ok = lambda m: truth_valid(sim, team, m)
        r = sim.robots[team]
        order = _order(team, self.style)
        if ok(PLACE_STONE):
            return PLACE_STONE
        if ok(PICK_STONE):
            return PICK_STONE
        if sim.stone_ready[team] and not r.stone:  # 先把手里的东西放掉再去接五色石
            pass
        elif len(r.items) < sim.cfg.carry_limit and (
                not r.items or math.hypot(r.x - TRANSFER[team][0], r.y - TRANSFER[team][1]) < 1000):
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


class Planner:
    """按"预计得分 / 预计耗时"选动作，并且只选终场前来得及做完的动作。

    会翻转对方塔顶、抢公共区解锁五色石，终局阶段自然转向封顶和翻转这类高分动作。
    """

    uses_truth = True

    def __call__(self, sim, team):
        c, r = sim.cfg, sim.robots[team]
        ok = lambda m: truth_valid(sim, team, m)
        if ok(PLACE_STONE):
            return PLACE_STONE
        if ok(PICK_STONE):
            return PICK_STONE
        left, speed = c.match_time - sim.t, sim.speed(team)
        climb = sim.duration(team, ("climb",))
        home = TRANSFER[team]

        def travel(src, level, dst, need):
            """从 src（所在层 level）走到 dst 并站到 need 层（None 为不限）的估计耗时。"""
            t = math.hypot(src[0] - dst[0], src[1] - dst[1]) / speed
            return t + (climb if need is not None and need != level else 0.0)

        full = sim.full_towers(team)
        hunting = not sim.unlocked[team] and sim.pedestal is None

        def top_value(i):
            v = 2 * c.top_points[SITES[i].level - 1] if sim.towers[i].top is not None \
                else c.top_points[SITES[i].level - 1]
            if hunting and len(full) >= 1 and (SITES[i].owner is None
                                               or any(SITES[j].owner is None for j in full)):
                v += 0.6 * c.stone_points  # 这一座会解锁保护法则
            return v

        def block_value(i):
            lv, n = SITES[i].level - 1, len(sim.towers[i].blocks)
            return (c.middle_points[lv] + 0.4 * c.top_points[lv]) if n else c.base_points[lv]

        def options(pos, level, items, room, t0):
            """从给定状态出发，各个放置 / 翻转动作的 (得分率, 动作)。"""
            out = []
            for s in SITES:
                i, p = s.id, (s.x, s.y)
                for m, a, v, need in ((PLACE_TOP + i, ("top", i), top_value, s.level),
                                      (FLIP_TOP + i, ("flip", i), top_value, s.level),
                                      (PLACE_BLOCK + i, ("place", i), block_value,
                                       None if s.level == 2 else 1)):
                    kind = a[0]
                    if s.owner == 1 - team:
                        continue
                    if kind == "flip":
                        if not (room and sim.towers[i].top == 1 - team):
                            continue
                    elif sim.towers[i].top is not None:
                        continue
                    elif kind == "top":
                        if TOP not in items or len(sim.towers[i].blocks) != 2:
                            continue
                    elif BLOCK not in items or len(sim.towers[i].blocks) >= 2:
                        continue
                    t = t0 + travel(pos, level, p, need) + sim.duration(team, a)
                    if t <= left:
                        out.append((v(i) / t, m))
            return out

        room = len(r.items) < c.carry_limit
        if sim.stone_ready[team]:  # 先把手里的东西放掉再去接五色石
            cands = options((r.x, r.y), r.level, r.items, False, 0.0)
            return max(cands)[1] if cands else WAIT
        if room and r.level == 1 and math.hypot(r.x - home[0], r.y - home[1]) < 1000:
            # 已经在传递区：顺手拿满
            pick = sim.duration(team, ("pick", BLOCK))
            for m, item in ((PICK_TOP, TOP), (PICK_BLOCK, BLOCK)):
                if ok(m) and (r.items or options(home, 1, [item], False, pick)):
                    if item == BLOCK or options(home, 1, r.items + [TOP], False, pick):
                        return m
        cands = options((r.x, r.y), r.level, r.items, room, 0.0)
        to_home = travel((r.x, r.y), r.level, home, 1) + sim.duration(team, ("pick", BLOCK))
        for m, item in ((PICK_TOP, TOP), (PICK_BLOCK, BLOCK)):
            if ok(m):
                nxt = options(home, 1, [item], False, to_home)
                if nxt:
                    cands.append((max(nxt)[0], m))
        return max(cands)[1] if cands else WAIT


class Random:
    uses_truth = True

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def __call__(self, sim, team):
        return self.rng.choice([m for m in range(DISCARD_BLOCK) if truth_valid(sim, team, m)])


def make(name, seed=None):
    return Random(seed) if name == "random" else Planner() if name == "planner" else Greedy(name)


NAMES = ("home", "l2", "flipper", "planner", "random")
