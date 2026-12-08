"""从每队 BR 的前向相机采样并保留本局的观测。"""
import math
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from common.config import PERF_KEYS, action_perf_key
from common.field import L2_HALF, L2_HEIGHT, PEDESTAL, PEDESTAL_HEIGHT, SITES, TRANSFER

SITE_SIGHT_HEIGHT = 175.0  # mm，统一用塔基中心高度作为塔位的检测点


def _height(level):
    return L2_HEIGHT if level == 2 else 0.0


def _visible(robot, camera_height, x, y, z):
    dx, dy = x - robot.x, y - robot.y
    hx, hy = robot.heading
    if hx * dx + hy * dy < -1e-9:
        return False
    eye = _height(robot.level) + camera_height
    if min(eye, z) >= L2_HEIGHT:
        return True
    # 先求投影线段穿过 L2 方形平台的区间，再检查区间内的最低视线高度。
    enter, leave = 0.0, 1.0
    for origin, delta in ((robot.x, dx), (robot.y, dy)):
        if abs(delta) < 1e-9:
            if abs(origin) > L2_HALF:
                return True
            continue
        a, b = (-L2_HALF - origin) / delta, (L2_HALF - origin) / delta
        enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
        if enter > leave:
            return True
    lowest = eye + (z - eye) * (enter if z >= eye else leave)
    return lowest >= L2_HEIGHT - 1e-9


@dataclass(frozen=True)
class TowerSighting:
    blocks: tuple = ()
    top: Optional[int] = None
    seen_tick: Optional[int] = None


class Perception:
    def __init__(self, cfg):
        self.towers = [TowerSighting() for _ in SITES]
        self.pedestal, self.pedestal_tick = None, None
        self.opponent = None  # (x, y, level, items, stone)，出视野即清空
        self.action, self.action_tick, self.timed_key = None, None, None
        self.perf = {key: getattr(cfg, key) for key in PERF_KEYS}
        self.samples = Counter()
        self.transfer = None
        self.delivered = (0, 0)  # 目击的对方入库数量下界

    def update(self, sim, team):
        r, o = sim.robots[team], sim.robots[1 - team]
        if r.action and r.action[0] == "arrive":
            return
        eye = sim.cfg.camera_height
        for site, tower in zip(SITES, sim.towers):
            if _visible(r, eye, site.x, site.y, _height(site.level) + SITE_SIGHT_HEIGHT):
                self.towers[site.id] = TowerSighting(tuple(tower.blocks), tower.top, sim.tick)
        if _visible(r, eye, *PEDESTAL, L2_HEIGHT + PEDESTAL_HEIGHT):
            self.pedestal, self.pedestal_tick = sim.pedestal, sim.tick

        if _visible(r, eye, *TRANSFER[o.team], 0.0):
            stock = tuple(sim.transfer[o.team][item] for item in ("block", "top"))
            before = self.transfer if self.transfer is not None else stock
            self.delivered = tuple(max(now, total + max(0, now - prev))
                                   for now, prev, total in zip(stock, before, self.delivered))
            self.transfer = stock
        else:
            self.transfer = None

        if (o.action and o.action[0] == "arrive") or not _visible(r, eye, o.x, o.y, _height(o.level) + eye):
            self.opponent = self.action = self.action_tick = self.timed_key = None
            return
        self._track_opponent(sim, o)

    def _track_opponent(self, sim, robot):
        previous = self.opponent
        if previous is not None and previous[2] == robot.level:
            speed = math.hypot(robot.x - previous[0], robot.y - previous[1]) / sim.cfg.dt
            if speed > 1e-9:
                key = "robot_speed"
                self.perf[key] = max(self.perf[key], speed) if self.samples[key] else speed
                self.samples[key] += 1

        if robot.action != self.action:
            if self.timed_key is not None:
                key = self.timed_key
                self.samples[key] += 1
                elapsed = (sim.tick - self.action_tick) * sim.cfg.dt
                self.perf[key] += (elapsed - self.perf[key]) / self.samples[key]
            self.action, self.action_tick = robot.action, sim.tick
            self.timed_key = None
            if previous is not None and self.action is not None:
                if self.action[0] == "place":
                    tower = self.towers[self.action[1]]
                    if tower.seen_tick == sim.tick:
                        self.timed_key = action_perf_key(self.action, bool(tower.blocks))
                else:
                    self.timed_key = action_perf_key(self.action)

        self.opponent = (robot.x, robot.y, robot.level, tuple(robot.items), robot.stone)

    def action_age(self, sim):
        return (sim.tick - self.action_tick) * sim.cfg.dt if self.action is not None else 0.0
