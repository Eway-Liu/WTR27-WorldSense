"""高层动作（README 中的"高维动作"）及其执行器。

策略只输出"做什么、去哪里"；Pilot 负责导航到操作位并触发仿真里的原子动作，
相当于真实机器人上的运动控制系统。
"""
import dataclasses
import heapq
import math
import random
import types

from common.field import PEDESTAL, SITES, TRANSFER, legal, team_side
from common.rules import BLOCK, TOP
from common.worldstate import MacroStatus
from strategy.actions import (GAZE_AUTO, DISCARD_BLOCK, FLIP_TOP, MACRO_TIMEOUT, N_MACROS, N_SITES, PICK_BLOCK, PICK_STONE, PICK_TOP,  # noqa: F401
                              PLACE_BLOCK, PLACE_STONE, PLACE_TOP, RETURN_BLOCK, RETURN_TOP, WAIT, macro_name)

from .gimbal import aim
from .sim import Command

WAIT_TIME = 1.0
OPPONENT_MEMORY = 3.0  # 对手最近一次被看到在这么多秒内，仍按其位置避让
STUCK_EPS = 5.0  # mm，一个 tick 内移动不到这个距离算没动


def primitive(m):
    """高层动作对应的仿真原子动作。"""
    if m == PICK_BLOCK:
        return ("pick", BLOCK)
    if m == PICK_TOP:
        return ("pick", TOP)
    if m == PICK_STONE:
        return ("pick_stone",)
    if m == PLACE_STONE:
        return ("stone",)
    if m == DISCARD_BLOCK:
        return ("discard",)
    if m == RETURN_BLOCK:
        return ("return", BLOCK)
    if m == RETURN_TOP:
        return ("return", TOP)
    if m == WAIT:
        return None
    kind, i = divmod(m - PLACE_BLOCK, N_SITES)
    return (("place", "top", "flip")[kind], i)


def macro_of(a):
    """原子动作对应的高层动作，没有对应的（上下 L2、入场）返回 None。"""
    kind = a[0]
    if kind == "pick":
        return PICK_BLOCK if a[1] == BLOCK else PICK_TOP
    if kind == "discard":
        return DISCARD_BLOCK
    if kind == "return":
        return RETURN_BLOCK if a[1] == BLOCK else RETURN_TOP
    if kind in ("pick_stone", "stone"):
        return PICK_STONE if kind == "pick_stone" else PLACE_STONE
    if kind in ("place", "top", "flip"):
        return {"place": PLACE_BLOCK, "top": PLACE_TOP, "flip": FLIP_TOP}[kind] + a[1]
    return None


def truth_valid(sim, team, m):
    """按仿真真值判断高层动作当前是否有意义（不要求机器人已到位）。只供规则基线使用。"""
    r, c = sim.robots[team], sim.cfg
    room = len(r.items) < c.carry_limit and not r.stone
    if m == WAIT:
        return True
    if m == PICK_BLOCK:
        return room and sim.transfer[team][BLOCK] > 0
    if m == PICK_TOP:  # 手里最多一个塔顶，避免拿了两个塔顶却无处可放而卡死
        return room and TOP not in r.items and sim.transfer[team][TOP] > 0
    if m == DISCARD_BLOCK:
        return BLOCK in r.items
    if m in (RETURN_BLOCK, RETURN_TOP):
        item = BLOCK if m == RETURN_BLOCK else TOP
        return item in r.items and sum(sim.transfer[team].values()) < c.transfer_capacity
    if m == PICK_STONE:
        return sim.stone_ready[team] and not r.items and not r.stone
    if m == PLACE_STONE:
        return r.stone and sim.pedestal is None
    kind, i = divmod(m - PLACE_BLOCK, N_SITES)
    if SITES[i].owner == 1 - team:
        return False
    tw = sim.towers[i]
    if kind == 0:
        return BLOCK in r.items and len(tw.blocks) < 2 and tw.top is None
    if kind == 1:
        return TOP in r.items and len(tw.blocks) == 2 and tw.top is None
    return room and tw.top == 1 - team


# ---------- 导航 ----------

def stands(sim, team, a):
    """执行原子动作 a 时可以站的位置 [(level, x, y)]。"""
    m, rad, reach = team_side(team), sim.cfg.robot_radius, sim.cfg.reach
    if a[0] == "discard":
        r = sim.robots[team]
        return [(r.level, r.x, r.y)]
    if a[0] in ("pick", "pick_stone", "return"):
        tx, ty = TRANSFER[team]
        return [(1, tx, ty - m * 450)]
    if a[0] == "stone":
        return [(2, 0.0, -600.0), (2, 0.0, 600.0), (2, 600.0, 0.0), (2, -600.0, 0.0)]
    s = SITES[a[1]]
    sx, sy = math.copysign(1, s.x), math.copysign(1, s.y)
    if s.level == 1:
        cands = [(1, sx * 2200, sy * 2200)] if s.owner is not None else [(1, sx * 2550, m * 600)]
    else:
        cands = [(2, sx * 1100, sy * 650), (2, sx * 650, sy * 1100)]
        if a[0] == "place":  # 塔基/中段可以站在 L1 上放进 L2 建塔处
            cands += [(1, sx * 1250, sy * 1900), (1, sx * 1900, sy * 1250)]
    return [(lv, x, y) for lv, x, y in cands if legal(team, lv, x, y, rad)
            and math.hypot(x - s.x, y - s.y) <= reach]


def links(team):
    """上下 L2 的位置对 [((x1, y1) 在 L1, (x2, y2) 在 L2)]。"""
    m = team_side(team)
    return ([((x, m * 1900), (x, m * 1150)) for x in (-600.0, 0.0, 600.0)]
            + [((s * 1900, m * 500), (s * 1150, m * 500)) for s in (-1, 1)])


def _waypoints(team, level):
    if level == 1:
        m = team_side(team)
        return [(2200.0, m * 2200), (-2200.0, m * 2200)]
    return [(600.0, -600.0), (-600.0, -600.0), (600.0, 600.0), (-600.0, 600.0)]


def _los(team, level, a, b, rad, obs):
    n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 100))
    for i in range(1, n + 1):
        x, y = a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n
        if not legal(team, level, x, y, rad):
            return False
        if obs and math.hypot(x - obs[0], y - obs[1]) < 2 * rad + 80:
            return False
    return True


def path(team, level, a, b, rad, obs=None):
    """同一层内从 a 到 b 的折线路径（不含 a）。obs 为需要绕开的对方机器人位置。"""
    rad -= 20
    if _los(team, level, a, b, rad, obs):
        return [b]
    nodes = [a, b] + _waypoints(team, level)
    if obs:
        d = 2 * rad + 300
        ring = [(obs[0] + d * math.cos(k * math.pi / 4), obs[1] + d * math.sin(k * math.pi / 4))
                for k in range(8)]
        nodes += [p for p in ring if legal(team, level, p[0], p[1], rad)]
    dist, prev, heap = {0: 0.0}, {}, [(0.0, 0)]
    while heap:
        d, i = heapq.heappop(heap)
        if i == 1:
            break
        if d > dist[i]:
            continue
        for j in range(1, len(nodes)):
            if j == i or not _los(team, level, nodes[i], nodes[j], rad, obs):
                continue
            nd = d + math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
            if nd < dist.get(j, math.inf):
                dist[j], prev[j] = nd, i
                heapq.heappush(heap, (nd, j))
    if 1 not in prev:
        return [b]
    out, i = [], 1
    while i != 0:
        out.append(nodes[i])
        i = prev[i]
    return out[::-1]


class Pilot:
    """把一个高层动作执行到底。每个 tick 调 command() 取得给仿真的 Command。

    只依据 WorldState 决策：不读真值判断目标是否可行、也不读真值定位对手；
    动作成败由仿真在执行时判定。
    """

    def __init__(self, team, seed=None):
        self.team = team
        self.rng = random.Random(seed)
        self.macro = None
        self.gaze = GAZE_AUTO
        self.result = None  # 上一个高层动作是否成功
        self._last = None   # 上一个高层动作的 MacroStatus
        self.route = None
        self.t0 = 0.0
        self.fired = False  # 原子动作已下达、结果还没从事件日志读到

    @property
    def idle(self):
        return self.macro is None

    @property
    def status(self):
        cur = None if self.macro is None else MacroStatus(self.macro, self.gaze, "running", self.t0, None)
        return types.SimpleNamespace(current=cur, last=self._last)

    @property
    def action(self):
        return None if self.macro is None else primitive(self.macro)

    def target(self):
        """当前动作作用的坐标（建塔处 / 传递区 / 基座），没有则 None。"""
        a = self.action
        if a is None:
            return None
        if a[0] in ("place", "top", "flip"):
            return SITES[a[1]].x, SITES[a[1]].y
        if a[0] in ("pick", "pick_stone", "return"):
            return TRANSFER[self.team]
        if a[0] == "stone":
            return PEDESTAL
        return None

    def set(self, sim, decision):
        """同一高层动作只更新注视目标返回 False；否则切换（旧动作记为 switched）并返回 True。"""
        m = decision.macro
        if self.macro == m:
            self.gaze = decision.gaze
            return False
        if self.macro is not None:
            self._end(sim, False, "switched")  # 先结束旧动作，状态里记的是旧注视目标
        self.gaze = decision.gaze
        self.macro, self.t0 = m, sim.t
        self.fired = False
        self.route = None
        self.stuck = 0
        self.blocked = 0
        self.dodge = 0
        self.last = None
        return True

    def abort(self, sim):
        if self.macro is not None:
            self._end(sim, False, "aborted")

    def _end(self, sim, ok, status=None):
        self.route = None
        self._last = MacroStatus(self.macro, self.gaze, status or ("ok" if ok else "failed"), self.t0, sim.t)
        self.macro, self.result = None, ok

    def _opponent(self, ws):
        """按 WorldState 取需要避让的对手位置 (x, y, level)，没有则 None。"""
        o = ws.opponent
        if o.x is None or o.y is None:
            return None
        if not (o.visible or (o.last_seen is not None and ws.t - o.last_seen <= OPPONENT_MEMORY)):
            return None
        return o.x, o.y, o.level

    def _plan(self, sim, ws, a, shuffle=False, avoid=False):
        """选操作位并规划路线：[(kind, level, x, y)]，kind 为 'go' 或 'climb'。"""
        r, c = sim.robots[self.team], sim.cfg
        opponent = self._opponent(ws)
        best = None
        cands = stands(sim, self.team, a)
        free = cands
        if opponent is not None:
            ox, oy, olv = opponent
            free = [s for s in cands if (olv is not None and olv != s[0])
                    or math.hypot(ox - s[1], oy - s[2]) >= 2 * c.robot_radius + 50]
        for lv, x, y in free or cands:  # 操作位全被对手占着时也先靠过去
            if lv == r.level:
                cost, link = math.hypot(x - r.x, y - r.y), None
            else:
                cost, link = math.inf, None
                for p1, p2 in links(self.team):
                    src, dst = (p1, p2) if r.level == 1 else (p2, p1)
                    d = (math.hypot(src[0] - r.x, src[1] - r.y) + math.hypot(x - dst[0], y - dst[1])
                         + sim.duration(self.team, ("climb",)) * sim.speed(self.team))
                    if shuffle:
                        d += self.rng.uniform(0, 3)
                    if d < cost:
                        cost, link = d, (src, dst)
            if shuffle:
                cost += self.rng.uniform(0, 2)
            if best is None or cost < best[0]:
                best = (cost, lv, x, y, link)
        if best is None:
            return None
        _, lv, x, y, link = best
        rad, pos = c.robot_radius, (r.x, r.y)
        obs = lambda level: opponent[:2] if avoid and opponent and opponent[2] in (None, level) else None
        route = []
        if link:
            src, dst = link
            route += [("go", r.level, *p)
                      for p in path(self.team, r.level, pos, src, rad, obs(r.level))]
            route.append(("climb", lv, *dst))
            pos = dst
        route += [("go", lv, *p) for p in path(self.team, lv, pos, (x, y), rad, obs(lv))]
        return route

    def command(self, sim, ws):
        """本 tick 给仿真的指令：移动 / 原子动作 + 云台瞄准。"""
        cmd = self._drive(sim, ws)
        gimbal, gimbal_self = aim(sim, self.team, ws, self.gaze, self)
        return dataclasses.replace(cmd, gimbal=gimbal, gimbal_self=gimbal_self)

    def _drive(self, sim, ws):
        r = sim.robots[self.team]
        if self.macro is None or r.action is not None:
            return Command()
        m = self.macro
        if m == WAIT:
            if sim.t >= self.t0 + WAIT_TIME - 1e-9:
                self._end(sim, True)
            return Command()
        a = primitive(m)
        if self.fired:  # 原子动作已结束，看事件日志里的结果
            done = [e[3] for e in sim.events[self.n_events:] if e[1] == self.team and e[2] == a]
            if done:
                self._end(sim, done[-1])
                return Command()
            self.fired = False  # 同一 tick 被对手抢先，动作没能开始
        if sim.t - self.t0 > MACRO_TIMEOUT:
            self._end(sim, False)
            return Command()
        # 到位就尝试，成败由仿真在执行时判定；站到位但车头没对准目标时先原地转向
        if sim.in_place(self.team, a):
            self.route = None
            if sim.positioned(self.team, a):
                self.fired, self.n_events = True, len(sim.events)
                return Command(action=a)
            p = sim.action_point(self.team, a)
            return Command(face=math.atan2(p[1] - r.y, p[0] - r.x))

        # 被挡住时：先绕开对方重新规划；还不行就随机让一下再换操作位
        pos = (r.x, r.y, r.level)
        # 被挡住的车沿墙每 tick 仍可能滑动不到 1 mm，按位移阈值判断，不能要求位置完全不变
        moved = (math.inf if self.last is None or self.last[2] != pos[2]
                 else math.hypot(pos[0] - self.last[0], pos[1] - self.last[1]))
        self.stuck = self.stuck + 1 if moved < STUCK_EPS else 0
        self.last = pos
        if self.stuck >= 4:
            self.stuck = 0
            self.blocked += 1
            if self.blocked % 3:
                self.route = self._plan(sim, ws, a, avoid=True)
            else:
                self.route = self._plan(sim, ws, a, shuffle=True, avoid=True)
                self.dodge = self.rng.randint(3, 8)
                self.dodge_dir = self.rng.choice((-1, 1))
        if self.route is None:
            self.route = self._plan(sim, ws, a)
        if not self.route:
            self.route = None
            return Command()
        kind, lv, x, y = self.route[0]
        if kind == "climb":
            if r.level == lv:
                self.route.pop(0)
                return Command()
            return Command(action=("climb",))
        dx, dy = x - r.x, y - r.y
        d = math.hypot(dx, dy)
        if d < 20:
            self.route.pop(0)
            if not self.route:
                self.route = None
            return Command()
        step = sim.speed(self.team) * sim.cfg.dt
        if self.dodge > 0:
            self.dodge -= 1
            return Command(move=(-dy / d * self.dodge_dir, dx / d * self.dodge_dir))
        k = 1 / d if d > step else 1 / step
        return Command(move=(dx * k, dy * k))
