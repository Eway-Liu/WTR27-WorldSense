"""无噪声代理前端：从仿真真值生成 FrameDetections（阶段 3 再加噪声）。"""
import math
from functools import lru_cache

import numpy as np

from common.field import L2_HALF, L2_HEIGHT, PEDESTAL, PEDESTAL_HEIGHT, SITES, TRANSFER
from common.rules import BLOCK, TOP
from common.worldstate import Holding
from common.detections import FrameDetections, Localization, MoverObs, PedestalObs, TowerObs, TransferObs
from sense.rig import CameraRig
from simulation.scene.sim_field import BLOCK_SKY, BLOCK_SOIL, Box

MAX_RANGE = 8000.0   # mm，最远可检测距离
NEAR = 200.0         # mm，相机前方小于此深度的点不成像（与 3D 相机仿真器一致）


def _height(level):
    return L2_HEIGHT if level == 2 else 0.0


def _tower_points():
    """[塔位 × 层 × 14, 3]：塔基、中段、塔顶三层的采样点（顶点与面心），与 3D 相机仿真器相同。

    空着的层按它将占据的空间采样：看到那里是空的，同样需要那片空间入镜。
    """
    points = []
    for s in SITES:
        z, layers = _height(s.level), []
        for size in (BLOCK_SOIL, BLOCK_SOIL, BLOCK_SKY):
            h = size / 2
            layers.append(Box("", s.x - h, s.x + h, s.y - h, s.y + h, z, z + size).sample_points())
            z += size
        points.append(layers)
    return np.array(points).reshape(-1, 3)


TOWER_POINTS = _tower_points()
BELOW_L2 = TOWER_POINTS[:, 2] < L2_HEIGHT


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


@lru_cache(maxsize=8)
def _unknown(n):
    v = np.full(n, 1.0 / n)
    v.flags.writeable = False
    return v


class SurrogateFrontend:
    def __init__(self, rig: CameraRig):
        self.rig = rig
        self._pose, self._ratios = None, None   # 最近一次的相机位姿与各塔各层可见比例

    def _camera(self, sim, team):
        """相机光心 (x, y, z)，z 以 L1 台面为 0。"""
        r = sim.robots[team]
        return (*self.rig.position(r.x, r.y, r.heading), _height(r.level) + self.rig.mount_height)

    def _visible(self, sim, team, x, y, z):
        """单个检测点是否可见：水平视场、距离与平台遮挡。用于对手、中央基座和传递区。"""
        ox, oy, eye = self._camera(sim, team)
        dx, dy = x - ox, y - oy
        dist = math.hypot(dx, dy)
        if dist > MAX_RANGE:
            return False
        if dist > 1e-9:
            diff = (math.atan2(dy, dx) - sim.camera_bearing(team) + math.pi) % (2 * math.pi) - math.pi
            if abs(diff) > self.rig.fov_h / 2 + 1e-9:
                return False
        return not _occluded_by_l2(ox, oy, eye, x, y, z)

    def _tower_visibility(self, sim, team):
        """[塔位, 层] 可见比例：该层采样点中落在画面内且未被平台遮挡的比例。不计塔与机器人的遮挡。"""
        pose = ox, oy, eye, bearing, pitch = (*self._camera(sim, team), sim.camera_bearing(team), self.rig.pitch)
        if pose == self._pose:   # 停着操作时位姿不变，塔位几何固定，直接沿用
            return self._ratios
        c, s, cp, sp = math.cos(bearing), math.sin(bearing), math.cos(pitch), math.sin(pitch)
        local = (TOWER_POINTS - (ox, oy, eye)) @ np.array([[c * cp, s, -c * sp], [s * cp, -c, -s * sp], [sp, 0.0, cp]])
        depth, right, up = local.T
        seen = ((depth > NEAR) & (depth < MAX_RANGE) & (np.abs(right) <= math.tan(self.rig.fov_h / 2) * depth)
                & (np.abs(up) <= math.tan(self.rig.fov_v / 2) * depth))
        # 视点和目标都不低于 L2 台面时不可能被挡，只逐点检查其余的
        for i in np.flatnonzero(seen if eye < L2_HEIGHT else seen & BELOW_L2).tolist():
            seen[i] = not _occluded_by_l2(ox, oy, eye, *TOWER_POINTS[i].tolist())
        self._pose, self._ratios = pose, seen.reshape(len(SITES), 3, -1).mean(axis=2).tolist()
        return self._ratios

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
        for site, tower, visible in zip(SITES, sim.towers, self._tower_visibility(sim, team)):
            if not any(visible):
                continue
            classes = [(3, tower.blocks[i] + 1 if len(tower.blocks) > i else 0) for i in (0, 1)]
            classes.append((4, 0 if tower.top is None else tower.top + 1))
            layers = [_one_hot(n, k) if v else _unknown(n) for v, (n, k) in zip(visible, classes)]
            frame.towers.append(TowerObs(site.id, tuple(visible), *layers))
        if self._visible(sim, team, *PEDESTAL, L2_HEIGHT + PEDESTAL_HEIGHT):
            frame.pedestal = PedestalObs(_one_hot(3, 0 if sim.pedestal is None else sim.pedestal + 1))
        cap = sim.cfg.transfer_capacity + 1
        for owner in (0, 1):
            if self._visible(sim, team, *TRANSFER[owner], 0.0):
                stock = sim.transfer[owner]
                frame.transfers.append(TransferObs(owner, _one_hot(cap, stock[BLOCK]),
                                                   _one_hot(cap, stock[TOP]),
                                                   1.0 if sim.stone_ready[owner] else 0.0))
