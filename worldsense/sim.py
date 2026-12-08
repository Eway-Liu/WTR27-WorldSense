"""比赛仿真核心：两台 BR、按时间表投放的 TR、建塔/翻转/五色石规则与计分。

机器人每个 tick 接收一个 Command（移动方向 + 可选的交互动作）。交互动作有耗时，
期间不能移动；动作结束时重新检查前提条件，被对手抢先则失败，物品留在手里。

动作用元组表示：
    ("pick", "block" | "top")   从本队传递区拿取
    ("place", tower_id)         放塔基/中段
    ("top", tower_id)           放塔顶（本队颜色朝上）
    ("flip", tower_id)          翻转对方塔顶
    ("pick_stone",)             在传递区接收五色石
    ("stone",)                  把五色石放上中央基座
    ("climb",)                  L1 <-> L2
"""
import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .config import Config, action_perf_key, perf_factors
from .field import BLUE, L2_HALF, PEDESTAL, RED, SITES, START, TRANSFER, legal, team_side
from .perception import Perception

BLOCK, TOP = "block", "top"


@dataclass
class Command:
    move: tuple = (0.0, 0.0)
    action: Optional[tuple] = None


@dataclass
class Tower:
    blocks: list = field(default_factory=list)  # 自下而上，元素为放置方队伍
    top: Optional[int] = None                   # 塔顶朝上一面的队伍


@dataclass
class Robot:
    team: int
    x: float
    y: float
    level: int = 1
    items: list = field(default_factory=list)
    stone: bool = False
    action: Optional[tuple] = None
    left: float = 0.0   # 当前动作剩余时间
    total: float = 0.0  # 当前动作总时长
    heading: tuple = (1.0, 0.0)


def construction_scores(cfg, towers, pedestal):
    scores = [0, 0]
    for site, tower in zip(SITES, towers):
        lv = site.level - 1
        for owner, points in zip(tower.blocks, (cfg.base_points, cfg.middle_points)):
            scores[owner] += points[lv]
        if tower.top is not None:
            scores[tower.top] += cfg.top_points[lv]
    if pedestal is not None:
        scores[pedestal] += cfg.stone_points
    return scores


class Sim:
    def __init__(self, cfg=None, seed=None, perf=(1.0, 1.0)):
        self.cfg = cfg or Config()
        self.rng = random.Random(seed)
        # 每队 BR 各性能参数的系数 {参数名: 系数}，> 1 更强：移动速度乘、动作耗时除
        self.perf = tuple(perf_factors(p) for p in perf)
        c = self.cfg
        self.tick = 0
        self.towers = [Tower() for _ in SITES]
        arrive = [c.arrive_time / self.perf[t]["robot_speed"] for t in (RED, BLUE)]  # 入场是走过来的
        self.robots = [Robot(t, *START[t], action=("arrive",), left=arrive[t], total=arrive[t],
                             heading=(0.0, -float(team_side(t))))  # 面向场地中线
                       for t in (RED, BLUE)]
        self.views = [Perception(c) for _ in (RED, BLUE)]
        self.transfer = [{BLOCK: 0, TOP: 0} for _ in range(2)]
        self.delivered = [{BLOCK: 0, TOP: 0} for _ in range(2)]
        self.next_delivery = [c.tr_first_delivery] * 2
        self.batch_idx = [0, 0]
        self.unlocked = [False, False]     # 保护法则
        self.stone_eta = [None, None]      # TR 把五色石送达传递区的时刻
        self.stone_ready = [False, False]  # 五色石在传递区等待交接
        self.pedestal = None               # 把五色石放上中央基座的队伍
        self.events = []                   # (t, team, action, success)
        # 决策层的状态，由 Pilot 填写
        self.macro = [None, None]          # 正在执行的高层动作 (编号, 开始时刻)
        self.last_macro = [None, None]     # 上一个高层动作 (编号, 是否成功, 开始时刻)

    @property
    def t(self):
        return self.tick * self.cfg.dt

    @property
    def done(self):
        return self.t >= self.cfg.match_time - 1e-9

    # ---------- 计分 ----------

    def scores(self):
        s = construction_scores(self.cfg, self.towers, self.pedestal)
        return [points + self.cfg.carry_points * sum(delivered.values())
                for points, delivered in zip(s, self.delivered)]

    def full_towers(self, team):
        return [i for i, tw in enumerate(self.towers) if tw.top == team]

    # ---------- 动作 ----------

    def param(self, team, key):
        """该队 BR 某项性能参数（PERF_KEYS 之一）的实际值。"""
        f = self.perf[team][key]
        return getattr(self.cfg, key) * f if key == "robot_speed" else getattr(self.cfg, key) / f

    def speed(self, team):
        return self.param(team, "robot_speed")

    def duration(self, team, a):
        has_base = a[0] == "place" and bool(self.towers[a[1]].blocks)
        return self.param(team, action_perf_key(a, has_base))

    def _near(self, r, p):
        return math.hypot(r.x - p[0], r.y - p[1]) <= self.cfg.reach + 1e-9

    def can(self, team, a):
        """不考虑机器人是否正忙，动作 a 的前提条件当前是否满足。"""
        r, c = self.robots[team], self.cfg
        kind = a[0]
        if kind == "pick":
            return (r.level == 1 and not r.stone and len(r.items) < c.carry_limit
                    and self.transfer[team][a[1]] > 0 and self._near(r, TRANSFER[team]))
        if kind == "pick_stone":
            return (r.level == 1 and self.stone_ready[team] and not r.items
                    and not r.stone and self._near(r, TRANSFER[team]))
        if kind == "stone":
            return (r.stone and r.level == 2 and self.pedestal is None
                    and self._near(r, PEDESTAL))
        if kind == "climb":
            return self.climb_target(team) is not None
        site, tw = SITES[a[1]], self.towers[a[1]]
        if site.owner == 1 - team or not self._near(r, (site.x, site.y)):
            return False
        if kind == "place":  # 规则 3.5.4：塔基/中段可以从 L1 放入 L2 建塔处
            return (BLOCK in r.items and len(tw.blocks) < 2 and tw.top is None
                    and (r.level == site.level or site.level == 2))
        if r.level != site.level:
            return False
        if kind == "top":
            return TOP in r.items and len(tw.blocks) == 2 and tw.top is None
        if kind == "flip":
            return tw.top == 1 - team and not r.stone and len(r.items) < c.carry_limit
        raise ValueError(a)

    def start(self, team, a):
        r = self.robots[team]
        if r.action is not None or not self.can(team, a):
            return False
        r.action = a
        r.left = r.total = self.duration(team, a)
        return True

    def climb_target(self, team):
        """上/下 L2 的落点，无法上下时返回 None。"""
        r, rad = self.robots[team], self.cfg.robot_radius
        inner, outer = L2_HALF - rad, L2_HALF + rad
        if r.level == 1:
            if max(abs(r.x), abs(r.y)) > outer + 250:
                return None
            cands = [(max(-inner, min(inner, r.x)), max(-inner, min(inner, r.y)))]
            level = 2
        else:
            cands = sorted([(-outer, r.y), (outer, r.y), (r.x, -outer), (r.x, outer)],
                           key=lambda p: math.hypot(p[0] - r.x, p[1] - r.y))
            cands = [p for p in cands if math.hypot(p[0] - r.x, p[1] - r.y) <= 2 * rad + 250]
            level = 1
        for x, y in cands:
            if self._free(r, level, x, y):
                return level, x, y
        return None

    def _free(self, r, level, x, y):
        rad = self.cfg.robot_radius
        o = self.robots[1 - r.team]
        if o.level == level and math.hypot(o.x - x, o.y - y) < 2 * rad:
            return False
        return legal(r.team, level, x, y, rad)

    def _finish(self, r):
        a, team = r.action, r.team
        r.action = None
        if a[0] == "arrive":
            return
        ok = self.can(team, a)
        if ok:
            self._apply(r, a)
        self.events.append((self.t, team, a, ok))

    def _apply(self, r, a):
        team, kind = r.team, a[0]
        if kind == "pick":
            self.transfer[team][a[1]] -= 1
            r.items.append(a[1])
        elif kind == "pick_stone":
            self.stone_ready[team] = False
            r.stone = True
        elif kind == "stone":  # 规则 3.6.9：首个安放的五色石唯一有效，其余作废
            self.pedestal = team
            for o in self.robots:
                o.stone = False
            self.stone_ready = [False, False]
            self.stone_eta = [None, None]
        elif kind == "climb":
            r.level, x, y = self.climb_target(team)
            self._move_to(r, x, y)
        else:
            tw = self.towers[a[1]]
            if kind == "place":
                r.items.remove(BLOCK)
                tw.blocks.append(team)
            elif kind == "top":
                r.items.remove(TOP)
                tw.top = team
            else:
                tw.top = team
            self._check_protection()

    def _check_protection(self):
        """规则 3.6.1/3.6.2：同时有两座全塔且至少一座在公共建塔处，永久解锁。"""
        for team in (RED, BLUE):
            if self.unlocked[team]:
                continue
            full = self.full_towers(team)
            if len(full) >= 2 and any(SITES[i].owner is None for i in full):
                self.unlocked[team] = True
                if self.pedestal is None:  # TR 去取五色石，期间不投放
                    self.stone_eta[team] = self.t + self.cfg.stone_fetch_time
                    self.next_delivery[team] += self.cfg.stone_fetch_time

    # ---------- 推进 ----------

    @staticmethod
    def _move_to(r, x, y):
        dx, dy = x - r.x, y - r.y
        length = math.hypot(dx, dy)
        if length > 1e-6:
            r.heading = (dx / length, dy / length)
        r.x, r.y = x, y

    def _move(self, r, mv):
        dx, dy = mv
        n = math.hypot(dx, dy)
        if n < 1e-9:
            return
        k = self.speed(r.team) * self.cfg.dt / max(n, 1.0)
        dx, dy = dx * k, dy * k
        for nx, ny in ((r.x + dx, r.y + dy), (r.x + dx, r.y), (r.x, r.y + dy)):
            if self._free(r, r.level, nx, ny):
                self._move_to(r, nx, ny)
                return

    def _tr(self):
        c, t = self.cfg, self.t
        for team in (RED, BLUE):
            if self.stone_eta[team] is not None and t >= self.stone_eta[team] - 1e-9:
                self.stone_eta[team] = None
                self.stone_ready[team] = True
            if t < self.next_delivery[team] - 1e-9:
                continue
            d = self.delivered[team]
            for _ in c.tr_cycle:  # 跳过已经送完的品类
                nb, nt = c.tr_cycle[self.batch_idx[team] % len(c.tr_cycle)]
                nb = min(nb, c.blocks_per_team - d[BLOCK])
                nt = min(nt, c.tops_per_team - d[TOP])
                if nb + nt:
                    break
                self.batch_idx[team] += 1
            else:
                self.next_delivery[team] = math.inf
                continue
            if sum(self.transfer[team].values()) + nb + nt > c.transfer_capacity:
                continue  # 传递区放不下，TR 原地等待
            for item, n in ((BLOCK, nb), (TOP, nt)):
                self.transfer[team][item] += n
                d[item] += n
            self.batch_idx[team] += 1
            self.next_delivery[team] = t + c.tr_period

    def step(self, commands):
        """推进一个 tick。commands 为 {team: Command}，缺省视为原地不动。"""
        if self.done:
            return
        order = [RED, BLUE]
        if self.rng.random() < 0.5:  # 同一 tick 内抢同一座塔时随机决定先后
            order.reverse()
        for team in order:
            r = self.robots[team]
            cmd = commands.get(team) or Command()
            if r.action is not None:
                r.left -= self.cfg.dt
                if r.left <= 1e-9:
                    self._finish(r)
                continue
            if cmd.action is not None and self.start(team, cmd.action):
                continue
            self._move(r, cmd.move)
        self.tick += 1
        self._tr()
        for team, view in enumerate(self.views):
            view.update(self, team)
