"""把对抗仿真（simulation/arena）的真值同步进场地场景模型，渲染云台相机画面、把物体投影到画面上。

两边共用 X/Y（+X 北、+Y 西，mm），高度基准不同：arena 以 L1 台面为 0，场景以地面为 0。
渲染只用于显示；检测仍来自代理前端。
"""
import math

import numpy as np
import pygame

from common.field import PEDESTAL, PEDESTAL_HEIGHT, SITES, TRANSFER, team_side
from common.rules import BLOCK, TOP
from simulation.scene.camera_frame import render_camera_frame
from simulation.scene.sim_field import (BLOCK_SOIL, L1_TOP_Z, L2_TOP_Z, TEAM_BLOCK_COLORS, TOP_BLUE, TOP_RED, Camera,
                                        ColoredBox, Field, Prism, TowerState)
from simulation.tools.sim_app import camera_scene_faces, shaded_faces

ROBOT_HEIGHT = 450.0
ITEM = 150.0                       # 手持物 / 库存方块边长
GOLD = (218, 165, 32)
SKY = (18, 22, 30)
ROBOT_COLORS = ((150, 95, 95), (95, 105, 175))   # 比方块暗淡，免得和地块混淆


def scene_z(level):
    """arena 层级的台面在场景中的高度。"""
    return L2_TOP_Z if level == 2 else L1_TOP_Z


def tower_states(sim):
    """sim.towers → {塔位 id: TowerState}。arena 的塔顶只有红面 / 蓝面朝上。"""
    return {s.id: TowerState(tuple(t.blocks), None if t.top is None else (TOP_RED, TOP_BLUE)[t.top])
            for s, t in zip(SITES, sim.towers)}


def camera_of(sim, team):
    """team 的云台相机：机器人平面位置加安装偏移、台面 + 安装高度、相机方位角与 rig 的视场。"""
    r, rig = sim.robots[team], sim.rig
    x, y = rig.position(r.x, r.y, r.heading)
    return Camera(x=x, y=y, height=rig.mount_height, ground_z=scene_z(r.level),
                  yaw_deg=math.degrees(sim.camera_bearing(team)), pitch_deg=math.degrees(rig.pitch),
                  fov_v_deg=math.degrees(rig.fov_v), aspect=rig.aspect, label=f"team{team}")


def _cube(name, cx, cy, z0, size, color):
    h = size / 2
    return ColoredBox(name, cx - h, cx + h, cy - h, cy + h, z0, z0 + size, color)


def _item_cubes(kind, team, cx, cy, z0):
    """一个地块 / 天空块 / 五色石的小方块（天空块拆成上红下蓝两半）。"""
    if kind == BLOCK:
        return [_cube("地块", cx, cy, z0, ITEM, TEAM_BLOCK_COLORS[team])]
    if kind == TOP:
        h = ITEM / 2
        return [ColoredBox("天空块红", cx - h, cx + h, cy - h, cy + h, z0 + h, z0 + ITEM, TEAM_BLOCK_COLORS[0]),
                ColoredBox("天空块蓝", cx - h, cx + h, cy - h, cy + h, z0, z0 + h, TEAM_BLOCK_COLORS[1])]
    return [_cube("五色石", cx, cy, z0, ITEM, GOLD)]


class ArenaScene:
    def __init__(self):
        self.field = Field()
        self.static = list(camera_scene_faces(self.field, []))  # 场地本身不随比赛变化

    # ---------- 几何 ----------

    def site_box(self, sim, site_id):
        """塔位上塔的包围盒（场景坐标 lo, hi）；空塔位按一层塔基的高度算。"""
        s = SITES[site_id]
        z0 = scene_z(s.level)
        height = max(tower_states(sim)[site_id].height, BLOCK_SOIL)
        h = BLOCK_SOIL / 2
        return np.array([s.x - h, s.y - h, z0]), np.array([s.x + h, s.y + h, z0 + height])

    def robot_box(self, sim, team):
        r, rad = sim.robots[team], sim.cfg.robot_radius
        z0 = scene_z(r.level)
        return np.array([r.x - rad, r.y - rad, z0]), np.array([r.x + rad, r.y + rad, z0 + ROBOT_HEIGHT])

    def transfer_box(self, owner):
        """传递区上放库存的区域。"""
        m = team_side(owner)
        y0, y1 = sorted((m * 3100.0, m * 3900.0))
        return np.array([-1800.0, y0, L1_TOP_Z]), np.array([-800.0, y1, L1_TOP_Z + ITEM])

    def pedestal_box(self):
        r, z = 135.0, L2_TOP_Z + PEDESTAL_HEIGHT
        return (np.array([PEDESTAL[0] - r, PEDESTAL[1] - r, L2_TOP_Z]),
                np.array([PEDESTAL[0] + r, PEDESTAL[1] + r, z + ITEM]))

    # ---------- 场景 ----------

    def _dynamic(self, sim, viewer):
        """塔、机器人（不含 viewer 自己：相机在它体内）、手持物、传递区库存、基座上的五色石。"""
        blocks, solids = Field(tower_states=tower_states(sim)).blocks(), []
        for r in sim.robots:
            if r.team == viewer:
                continue
            lo, hi = self.robot_box(sim, r.team)
            solids.append((Prism(f"robot{r.team}", lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]),
                           ROBOT_COLORS[r.team]))
            held = r.items + (["stone"] if r.stone else [])
            for i, kind in enumerate(held):
                blocks += _item_cubes(kind, r.team, r.x, r.y + (i - (len(held) - 1) / 2) * 180, hi[2])
        for t in (0, 1):
            m = team_side(t)
            stock = ([BLOCK] * sim.transfer[t][BLOCK] + [TOP] * sim.transfer[t][TOP]
                     + (["stone"] if sim.stone_ready[t] else []))
            for i, kind in enumerate(stock):
                blocks += _item_cubes(kind, t, -1050 - (i // 3) * 260, m * 3500 - (i % 3 - 1) * 280, L1_TOP_Z)
        if sim.pedestal is not None:
            blocks += _item_cubes("stone", sim.pedestal, *PEDESTAL, L2_TOP_Z + PEDESTAL_HEIGHT)
        faces = list(camera_scene_faces(self.field, blocks))[len(self.static):]
        for shape, color in solids:
            faces += list(shaded_faces(shape, color))
        return faces

    def render(self, sim, team, size=(384, 216)):
        """team 的云台相机画面。"""
        return render_camera_frame(camera_of(sim, team), self.static + self._dynamic(sim, team), size, SKY)

    def project_box(self, sim, team, lo, hi, size):
        """轴对齐盒子在 team 相机画面中的包围矩形（裁剪到画面内）；在相机后面或完全出画返回 None。"""
        cam = camera_of(sim, team)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        local = cam.to_camera(corners)
        near = cam.near
        front = [p for p in local if p[2] > near]
        if not front:
            return None
        edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
        for i, j in edges:   # 跨过近平面的棱取交点
            a, b = local[i], local[j]
            if (a[2] > near) != (b[2] > near):
                front.append(a + (b - a) * (near - a[2]) / (b[2] - a[2]))
        px = cam.image_points(np.array(front), size)
        x0, y0 = px.min(axis=0)
        x1, y1 = px.max(axis=0)
        rect = pygame.Rect(math.floor(x0), math.floor(y0), math.ceil(x1 - x0) + 1, math.ceil(y1 - y0) + 1)
        rect = rect.clip(pygame.Rect(0, 0, *size))
        return rect if rect.width > 0 and rect.height > 0 else None
