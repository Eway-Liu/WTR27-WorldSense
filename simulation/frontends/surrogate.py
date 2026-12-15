"""无噪声代理前端：从仿真真值生成 FrameDetections（阶段 3 再加噪声）。"""
import math
from functools import lru_cache

import numpy as np

from common.field import L2_HALF, L2_HEIGHT, PEDESTAL, PEDESTAL_HEIGHT, SITES, TRANSFER
from common.rules import BLOCK, TOP
from common.worldstate import Holding
from common.detections import FrameDetections, Localization, MoverObs, PedestalObs, TowerObs, TransferObs
from sense.rig import CameraRig

SITE_SIGHT_HEIGHT = 175.0  # mm，塔位检测点统一取塔基中心高度
MAX_RANGE = 8000.0         # mm，最远可检测距离


def _height(level):
    return L2_HEIGHT if level == 2 else 0.0


def _occluded_by_l2(ox, oy, eye, x, y, z):
    """从 (ox, oy, eye) 到 (x, y, z) 的视线是否被 L2 方形平台挡住（移植自旧 perception）。"""
    dx, dy = x - ox, y - oy
    if min(eye, z) >= L2_HEIGHT:
        return False
    enter, leave = 0.0, 1.0
    for origin, delta in ((ox, dx), (oy, dy)):
        if abs(delta) < 1e-9:
            if abs(origin) > L2_HALF:
                return False
            continue
        a, b = (-L2_HALF - origin) / delta, (L2_HALF - origin) / delta
        enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
        if enter > leave:
            return False
    lowest = eye + (z - eye) * (enter if z >= eye else leave)
    return lowest < L2_HEIGHT - 1e-9


@lru_cache(maxsize=64)
def _one_hot(n, i):
    v = np.zeros(n)
    v[i] = 1.0
    v.flags.writeable = False
    return v


class SurrogateFrontend:
    def __init__(self, rig: CameraRig):
        self.rig = rig

    def _visible(self, sim, team, x, y, z):
        r = sim.robots[team]
        dx, dy = x - r.x, y - r.y
        dist = math.hypot(dx, dy)
        if dist > MAX_RANGE:
            return False
        if dist > 1e-9:
            diff = (math.atan2(dy, dx) - sim.camera_bearing(team) + math.pi) % (2 * math.pi) - math.pi
            if abs(diff) > self.rig.fov_h / 2 + 1e-9:
                return False
        eye = _height(r.level) + self.rig.mount_height
        return not _occluded_by_l2(r.x, r.y, eye, x, y, z)

    def observe(self, sim, team, movers_only=False):
        """movers_only 时只检测对手（供只需避让的规则基线使用）。"""
        r = sim.robots[team]
        loc = Localization(sim.t, r.x, r.y, math.atan2(r.heading[1], r.heading[0]), np.zeros((3, 3)))
        frame = FrameDetections(sim.t, "gimbal", loc, [], None, [], [], None)
        if r.action and r.action[0] == "arrive":
            return [frame]
        if r.gimbal_self:
            frame.self_holding = Holding.known(r.items.count(BLOCK), TOP in r.items, r.stone)
            return [frame]

        if not movers_only:
            self._observe_field(sim, team, frame)
        o = sim.robots[1 - team]
        if not (o.action and o.action[0] == "arrive") and \
                self._visible(sim, team, o.x, o.y, _height(o.level) + self.rig.mount_height):
            frame.movers.append(MoverObs(o.x, o.y, np.zeros((2, 2)), o.level,
                                         2 * sim.cfg.robot_radius, 1.0, None))
        return [frame]

    def _observe_field(self, sim, team, frame):
        """塔位、中央基座与双方传递区。"""
        for site, tower in zip(SITES, sim.towers):
            if self._visible(sim, team, site.x, site.y, _height(site.level) + SITE_SIGHT_HEIGHT):
                layers = [_one_hot(3, tower.blocks[i] + 1 if len(tower.blocks) > i else 0) for i in (0, 1)]
                top = _one_hot(4, 0 if tower.top is None else tower.top + 1)
                frame.towers.append(TowerObs(site.id, (1, 1, 1), layers[0], layers[1], top))
        if self._visible(sim, team, *PEDESTAL, L2_HEIGHT + PEDESTAL_HEIGHT):
            frame.pedestal = PedestalObs(_one_hot(3, 0 if sim.pedestal is None else sim.pedestal + 1))
        cap = sim.cfg.transfer_capacity + 1
        for owner in (0, 1):
            if self._visible(sim, team, *TRANSFER[owner], 0.0):
                stock = sim.transfer[owner]
                frame.transfers.append(TransferObs(owner, _one_hot(cap, stock[BLOCK]),
                                                   _one_hot(cap, stock[TOP]),
                                                   1.0 if sim.stone_ready[owner] else 0.0))
