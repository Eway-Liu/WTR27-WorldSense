"""比赛仿真核心：两台 BR、按时间表投放的 TR、建塔/翻转/五色石规则与计分。

机器人每个 tick 接收一个 Command（移动方向 + 可选的交互动作 + 车头目标航向 + 云台）。交互动作有耗时，
期间不能移动；动作结束时重新检查前提条件，被对手抢先则失败，物品留在手里。
底盘是全向的：车头航向独立于移动方向，以 turn_speed 转向；建塔处、传递区、基座上的动作要求车头朝向目标。

动作用元组表示：
    ("pick", "block" | "top")   从本队传递区拿取
    ("place", tower_id)         放塔基/中段
    ("top", tower_id)           放塔顶（本队颜色朝上）
    ("flip", tower_id)          翻转对方塔顶
    ("pick_stone",)             在传递区接收五色石
    ("stone",)                  把五色石放上中央基座
    ("climb",)                  L1 <-> L2
    ("discard",)                丢弃手中地块（失误，地块作废，BR 被暂停）
    ("return", "block" | "top") 把手持物放回本队传递区
    ("fail", a)                 内部：站位正确但前提不满足的失败尝试，耗时为 a 的一部分
"""
import math
import random
from dataclasses import dataclass, field
from typing import Optional

from common.config import Config, action_perf_key, perf_factors
from common.field import BLUE, L2_HALF, PEDESTAL, RED, SITES, START, TRANSFER, legal, team_side
from common.rules import BLOCK, TOP, construction_scores, next_batch, protected  # noqa: F401

from sense.rig import CameraRig


@dataclass
class Command:
    move: tuple = (0.0, 0.0)
    action: Optional[tuple] = None
    gimbal: Optional[float] = None
    gimbal_self: bool = False
    face: Optional[float] = None   # 车头目标航向（绝对方位角）；None 时移动中朝向移动方向，静止时保持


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
    heading: tuple = (1.0, 0.0)  # 车头朝向（单位向量），独立于移动方向
    gimbal: float = 0.0          # 云台相对车头的转角
    gimbal_self: bool = False    # 是否正对本机载物位


class Sim:
    def __init__(self, cfg=None, seed=None, perf=(1.0, 1.0), rig=None):
        self.cfg = cfg or Config()
        self.rig = rig or CameraRig()
        self.voided = [0, 0]               # 每队作废（被丢弃）的地块数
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
        self.transfer = [{BLOCK: 0, TOP: 0} for _ in range(2)]
        self.delivered = [{BLOCK: 0, TOP: 0} for _ in range(2)]
        self.next_delivery = [c.tr_first_delivery] * 2
        self.batch_idx = [0, 0]
        self.unlocked = [False, False]     # 保护法则
        self.stone_eta = [None, None]      # TR 把五色石送达传递区的时刻
        self.stone_ready = [False, False]  # 五色石在传递区等待交接
        self.pedestal = None               # 把五色石放上中央基座的队伍
        self.unlock_times = [None, None]
        self.stone_scores = None          # 刚计入五色石时，保留同 tick 内的操作顺序
        self.closing_scores = [0, 0]      # 最后 30 秒开始时
        self.events = []                   # (t, team, action, success)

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

    def winner(self):
        """V3 §9.1–9.2d。仍需裁判评定时返回 None。"""
        scores = self.scores()
        if scores[0] != scores[1]:
            return RED if scores[0] > scores[1] else BLUE
        if self.pedestal is not None:
            return self.pedestal

        def key(team):
            parts = [0, 0]
            for site, tower in zip(SITES, self.towers):
                parts[site.level - 1] += tower.blocks.count(team) + (tower.top == team)
            return len(self.full_towers(team)), parts[1], parts[0]

        red, blue = key(RED), key(BLUE)
        return None if red == blue else RED if red > blue else BLUE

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
        if a[0] == "discard":
            return self.cfg.discard_pause_time  # 固定，不受性能系数影响
        if a[0] == "fail":
            return self.cfg.fail_time_ratio * self.duration(team, a[1])
        has_base = a[0] == "place" and bool(self.towers[a[1]].blocks)
        return self.param(team, action_perf_key(a, has_base))

    def _near(self, r, p):
        return math.hypot(r.x - p[0], r.y - p[1]) <= self.cfg.reach + 1e-9

    def camera_bearing(self, team):
        """相机绝对方位角：车头方位 + 云台转角。"""
        r = self.robots[team]
        return math.atan2(r.heading[1], r.heading[0]) + r.gimbal

    def action_point(self, team, a):
        """动作作用的坐标（建塔处 / 传递区 / 基座），丢弃与上下 L2 返回 None。"""
        kind = a[0]
        if kind in ("pick", "pick_stone", "return"):
            return TRANSFER[team]
        if kind == "stone":
            return PEDESTAL
        if kind in ("place", "top", "flip"):
            return SITES[a[1]].x, SITES[a[1]].y
        return None

    def facing(self, team, a):
        """车头是否朝向动作目标（没有目标的动作恒为 True）。"""
        p = self.action_point(team, a)
        if p is None:
            return True
        r = self.robots[team]
        if math.hypot(p[0] - r.x, p[1] - r.y) < 1e-6:
            return True
        diff = math.atan2(p[1] - r.y, p[0] - r.x) - math.atan2(r.heading[1], r.heading[0])
        return abs((diff + math.pi) % (2 * math.pi) - math.pi) <= self.cfg.face_tolerance + 1e-9

    def positioned(self, team, a):
        """站位、平台、忙闲与车头朝向：机器人此刻能否开始尝试动作 a。"""
        return self.in_place(team, a) and self.facing(team, a)

    def in_place(self, team, a):
        """只看站位、平台与忙闲（不看车头朝向）。"""
        r = self.robots[team]
        if r.action is not None:
            return False
        kind = a[0]
        if kind == "discard":
            return True
        if kind in ("pick", "pick_stone", "return"):
            return r.level == 1 and self._near(r, TRANSFER[team])
        if kind == "stone":
            return r.level == 2 and self._near(r, PEDESTAL)
        if kind == "climb":
            return self.climb_target(team) is not None
        site = SITES[a[1]]
        if site.owner == 1 - team or not self._near(r, (site.x, site.y)):
            return False
        if kind == "place":  # 规则 3.5.4：塔基/中段可以从 L1 放入 L2 建塔处
            return r.level == site.level or site.level == 2
        return r.level == site.level

    def can(self, team, a, need_facing=True):
        """positioned 且目标与手持物条件也满足；need_facing=False 时不要求车头已对准（人工操作会先自动转向）。"""
        if not (self.positioned(team, a) if need_facing else self.in_place(team, a)):
            return False
        r, c = self.robots[team], self.cfg
        kind = a[0]
        if kind == "discard":
            return BLOCK in r.items
        if kind == "return":
            return a[1] in r.items and sum(self.transfer[team].values()) < c.transfer_capacity
        if kind == "pick":
            return (not r.stone and len(r.items) < c.carry_limit and self.transfer[team][a[1]] > 0)
        if kind == "pick_stone":
            return self.stone_ready[team] and not r.items and not r.stone
        if kind == "stone":
            return r.stone and self.pedestal is None
        if kind == "climb":
            return True
        tw = self.towers[a[1]]
        if kind == "place":
            return BLOCK in r.items and len(tw.blocks) < 2 and tw.top is None
        if kind == "top":
            return TOP in r.items and len(tw.blocks) == 2 and tw.top is None
        if kind == "flip":
            return tw.top == 1 - team and not r.stone and len(r.items) < c.carry_limit
        raise ValueError(a)

    def start(self, team, a):
        """未站到位返回 False；站到位但前提不满足则进入失败尝试（耗时、记失败事件），仍返回 True。"""
        if not self.positioned(team, a):
            return False
        r = self.robots[team]
        r.action = a if self.can(team, a) else ("fail", a)
        r.left = r.total = self.duration(team, r.action)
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
        if a[0] == "fail":
            self.events.append((self.t, team, a[1], False))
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
            self.stone_scores = self.scores()
            for o in self.robots:
                o.stone = False
            self.stone_ready = [False, False]
            self.stone_eta = [None, None]
        elif kind == "discard":
            r.items.remove(BLOCK)
            self.voided[team] += 1
        elif kind == "return":
            r.items.remove(a[1])
            self.transfer[team][a[1]] += 1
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
            if protected(full):
                self.unlocked[team] = True
                if self.pedestal is None:  # TR 去取五色石，期间不投放
                    self.unlock_times[team] = self.t
                    self.stone_eta[team] = self.t + self.cfg.stone_fetch_time
                    self.next_delivery[team] += self.cfg.stone_fetch_time

    # ---------- 推进 ----------

    @staticmethod
    def _move_to(r, x, y):
        r.x, r.y = x, y

    def _turn(self, r, cmd):
        """车头以不超过 turn_speed*dt 的步长转向目标航向。"""
        target = cmd.face
        if target is None:
            dx, dy = cmd.move
            if math.hypot(dx, dy) < 1e-9:
                return
            target = math.atan2(dy, dx)
        yaw = math.atan2(r.heading[1], r.heading[0])
        side = team_side(r.team)   # 在本队视角下归一化，正后方的目标两队互为镜像地转
        diff = side * ((side * (target - yaw) + math.pi) % (2 * math.pi) - math.pi)
        step = self.cfg.turn_speed * self.cfg.dt
        yaw += max(-step, min(step, diff))
        r.heading = (math.cos(yaw), math.sin(yaw))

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
            batch = next_batch(c, d, self.batch_idx[team])
            if batch is None:
                self.next_delivery[team] = math.inf
                continue
            nb, nt, next_idx = batch
            if sum(self.transfer[team].values()) + nb + nt > c.transfer_capacity:
                continue  # 传递区放不下，TR 原地等待
            for item, n in ((BLOCK, nb), (TOP, nt)):
                self.transfer[team][item] += n
                d[item] += n
            self.batch_idx[team] = next_idx
            self.next_delivery[team] = t + c.tr_period

    def _gimbal(self, r, cmd):
        """云台以不超过 pan_speed*dt 的步长逼近目标相对转角，限位内沿区间移动，不绕过 ±π 接缝。"""
        rig, side = self.rig, team_side(r.team)
        # 转角在本队视角（蓝方取反）下归一化，±π 接缝两队互为镜像：否则正后方的目标双方都转到 −π
        self_pan = side * rig.self_view_pan
        if cmd.gimbal_self:
            if abs(abs(rig.self_view_pan) - math.pi) < 1e-9 and r.gimbal != 0:
                self_pan = math.copysign(math.pi, r.gimbal)   # ±π 是同一朝向，取离当前云台近的一侧；恰在正前方时按队伍侧
            target = self_pan
        elif cmd.gimbal is not None:
            body = math.atan2(r.heading[1], r.heading[0])
            target = side * ((side * (cmd.gimbal - body) + math.pi) % (2 * math.pi) - math.pi)
            r.gimbal_self = False
        else:
            return
        target = max(-rig.pan_limit, min(rig.pan_limit, target))
        step = rig.pan_speed * self.cfg.dt
        r.gimbal += max(-step, min(step, target - r.gimbal))
        if cmd.gimbal_self:
            diff = (r.gimbal - self_pan + math.pi) % (2 * math.pi) - math.pi
            r.gimbal_self = abs(diff) < math.radians(5)

    def step(self, commands):
        """推进一个 tick。commands 为 {team: Command}，缺省视为原地不动。"""
        if self.done:
            return
        if self.tick == math.ceil((self.cfg.match_time - 30) / self.cfg.dt - 1e-9):
            self.closing_scores = self.scores()
        order = [RED, BLUE]
        if self.rng.random() < 0.5:  # 同一 tick 内抢同一座塔时随机决定先后
            order.reverse()
        for team in order:
            r = self.robots[team]
            cmd = commands.get(team) or Command()
            self._gimbal(r, cmd)
            if r.action is not None:
                r.left -= self.cfg.dt
                if r.left <= 1e-9:
                    self._finish(r)
                continue
            self._turn(r, cmd)
            if cmd.action is not None and self.start(team, cmd.action):
                continue
            self._move(r, cmd.move)
        self.tick += 1
        self._tr()
