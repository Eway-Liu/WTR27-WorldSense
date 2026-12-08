"""ABU Robocon 2027 场地几何 + 相机视锥覆盖判定（纯 numpy，无 GUI）。

包括场地和方块几何、逐块可见性，以及用于估计全塔能否入镜的采样覆盖率。

坐标系（**场地坐标系**，单位 mm）
--------------------------------
    x   正北
    y   正西
    z   向上（地面 z=0）
原点取场地中心，与任务规划用的坐标一致。

场地参数来源：`../rules_v3/规则V3.md` 第 2 章术语表
    地面区域   11000 × 11000
    第1层 L1   6000 × 6000，高出地面 600
    第2层 L2   3000 × 3000，高出 L1 300（即离地 900）
    建造位     500 × 500，L1 六处、L2 四处（V3 附录 3）
    塔         2 × 土块(350) + 1 × 天空块(200) = 900 高

相机约定
--------
``yaw``   绕 z 轴，0° = 朝正北 (+x)，俯视逆时针为正
``pitch`` 抬头为正（单位度）；0° = 水平
视场      D435i 彩色：1280×720，垂直 42.7°（可由 ``fov_v_deg`` 改）
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 支持从 simulation 目录直接运行脚本，同时复用项目的塔位数据。
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from field_layout import BUILD_SITE_HALF_MM, TOWER_SITE_CENTERS_MM

# --------------------------------------------------------------------------- #
# 规则书里的场地常量（mm）
# --------------------------------------------------------------------------- #
GROUND_SIZE = 11000.0
L1_SIZE = 6000.0
L1_TOP_Z = 600.0
L2_SIZE = 3000.0
L2_TOP_Z = 900.0
APPROACH_WIDTH = 1000.0
RAMP_LENGTH = 3500.0
STEP_DEPTH = 300.0
STEP_HEIGHT = 150.0
BUILD_BOX_SIZE = 2 * BUILD_SITE_HALF_MM
BLOCK_SOIL = 350.0
BLOCK_SKY = 200.0
TOWER_HEIGHT = 2 * BLOCK_SOIL + BLOCK_SKY      # 900

#: D435i 彩色相机（1280×720）的垂直视场角（度）
DEFAULT_FOV_V = 42.7
DEFAULT_ASPECT = 1280.0 / 720.0
CAMERA_IMAGE_HEIGHT = 720

# 顶点顺序与 Box.corners() 一致，每项为 (固定轴, 低/高面, 四个顶点)。
BOX_FACES = (
    (2, 1, (1, 5, 7, 3)), (2, 0, (0, 4, 6, 2)),
    (1, 0, (0, 4, 5, 1)), (1, 1, (2, 6, 7, 3)),
    (0, 0, (0, 2, 3, 1)), (0, 1, (4, 6, 7, 5)),
)
BOX_EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7),
             (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_CORNER_SIDES = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
_AXES = np.arange(3)
_MIN_IMAGE_AREA = 1e-10  # 归一化像平面上的浮点容差


@dataclass(frozen=True)
class Box:
    """轴对齐长方体（场地坐标系，mm）。"""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float

    def corners(self) -> np.ndarray:
        """8 个顶点，形状 (8, 3)。"""
        return self.bounds()[_CORNER_SIDES, _AXES]

    def bounds(self) -> np.ndarray:
        return np.array([(self.x0, self.y0, self.z0), (self.x1, self.y1, self.z1)], np.float64)

    def faces(self) -> list[np.ndarray]:
        """按 BOX_FACES 的顺序给出各面的四个顶点。"""
        corners = self.corners()
        return [corners[list(indices)] for _, _, indices in BOX_FACES]

    def top_at(self, x: float, y: float) -> float:
        return self.z1

    def sample_points(self, grid: int = 0) -> np.ndarray:
        """用于可见性判定的采样点。

        ``grid=0`` → 8 顶点 + 6 面心（14 点，够用且快）；
        ``grid=n`` → 每个面再打 n×n 网格，更严格但更慢。
        """
        if grid <= 0:
            cx = (self.x0 + self.x1) / 2.0
            cy = (self.y0 + self.y1) / 2.0
            cz = (self.z0 + self.z1) / 2.0
            faces = [
                (cx, cy, self.z0), (cx, cy, self.z1),
                (cx, self.y0, cz), (cx, self.y1, cz),
                (self.x0, cy, cz), (self.x1, cy, cz),
            ]
            return np.vstack([self.corners(), np.array(faces, np.float64)])

        us = (np.arange(grid) + 0.5) / grid
        pts = []

        def lin(a, b):
            return a + (b - a) * us

        for u in us:
            for v in us:
                pts.append((lin(self.x0, self.x1)[0] * 0 + self.x0 + (self.x1 - self.x0) * u,
                            self.y0 + (self.y1 - self.y0) * v, self.z0))
                pts.append((self.x0 + (self.x1 - self.x0) * u,
                            self.y0 + (self.y1 - self.y0) * v, self.z1))
                pts.append((self.x0 + (self.x1 - self.x0) * u, self.y0,
                            self.z0 + (self.z1 - self.z0) * v))
                pts.append((self.x0 + (self.x1 - self.x0) * u, self.y1,
                            self.z0 + (self.z1 - self.z0) * v))
                pts.append((self.x0, self.y0 + (self.y1 - self.y0) * u,
                            self.z0 + (self.z1 - self.z0) * v))
                pts.append((self.x1, self.y0 + (self.y1 - self.y0) * u,
                            self.z0 + (self.z1 - self.z0) * v))
        return np.vstack([self.corners(), np.array(pts, np.float64)])


@dataclass(frozen=True)
class Ramp(Box):
    """向 +X 下降的楔形坡道。"""

    @property
    def slope(self) -> float:
        return (self.z1 - self.z0) / (self.x1 - self.x0)

    def top_at(self, x: float, y: float) -> float:
        return self.z1 - (x - self.x0) * self.slope

    def corners(self) -> np.ndarray:
        points = super().corners()
        points[4:, 2] = self.z0
        return points


@dataclass(frozen=True)
class Approach:
    ramp: Ramp
    transfer: Box
    steps: tuple[Box, ...]


# 键为方块与 BOX_FACES 面索引，值为物理表面上的可见多边形（世界坐标）。
VisibleSurfaces = dict[tuple[Box, int], list[np.ndarray]]


@dataclass
class Field:
    """整块场地：地面、L1、L2 以及全部十座塔。"""

    ground: Box = field(default_factory=lambda: Box(
        "ground", -GROUND_SIZE / 2, GROUND_SIZE / 2,
        -GROUND_SIZE / 2, GROUND_SIZE / 2, 0.0, 0.0))
    l1: Box = field(default_factory=lambda: Box(
        "L1", -L1_SIZE / 2, L1_SIZE / 2, -L1_SIZE / 2, L1_SIZE / 2, 0.0, L1_TOP_Z))
    l2: Box = field(default_factory=lambda: Box(
        "L2", -L2_SIZE / 2, L2_SIZE / 2, -L2_SIZE / 2, L2_SIZE / 2,
        L1_TOP_Z, L2_TOP_Z))
    towers: list[Box] = field(default_factory=list)
    approaches: tuple[Approach, ...] = field(init=False)

    def __post_init__(self):
        # V3 附录 3：楼梯南端距 L1 南边 300 mm，依次向北连接传递区和坡道。
        step_start = self.l1.x0 + 300.0
        transfer_start = step_start + 3 * STEP_DEPTH
        ramp_start = transfer_start + APPROACH_WIDTH
        approaches = []
        for team, y0, y1 in (("红队", self.l1.y1, self.l1.y1 + APPROACH_WIDTH),
                             ("蓝队", self.l1.y0 - APPROACH_WIDTH, self.l1.y0)):
            steps = tuple(Box(f"{team}阶梯 {i + 1}", step_start + i * STEP_DEPTH,
                              step_start + (i + 1) * STEP_DEPTH, y0, y1, 0.0, (i + 1) * STEP_HEIGHT)
                          for i in range(3))
            transfer = Box(f"{team}传递区", transfer_start, ramp_start, y0, y1, 0.0, self.l1.z1)
            ramp = Ramp(f"{team}坡道", ramp_start, ramp_start + RAMP_LENGTH, y0, y1, 0.0, self.l1.z1)
            approaches.append(Approach(ramp, transfer, steps))
        self.approaches = tuple(approaches)
        if not self.towers:
            half_block = BLOCK_SOIL / 2
            for site_id, (x, y) in self.build_positions().items():
                platform = self.platform_at(x, y)
                self.towers.append(Box(f"{platform.name} #{site_id}", x - half_block, x + half_block,
                                       y - half_block, y + half_block, platform.z1,
                                       platform.z1 + TOWER_HEIGHT))

    @staticmethod
    def build_positions() -> dict[int, tuple[float, float]]:
        """返回场地塔位编号和对应的 (X, Y) 中心。"""
        return {site_id: (x, y) for site_id, x, y in TOWER_SITE_CENTERS_MM}

    def platform_at(self, x: float, y: float) -> Box:
        """按平面位置选最高的表面；场地平台外以地面为基准。"""
        surfaces = (shape for shape in self.occluders
                    if shape.x0 <= x <= shape.x1 and shape.y0 <= y <= shape.y1)
        return max(surfaces, key=lambda shape: shape.top_at(x, y), default=self.ground)

    @property
    def occluders(self) -> tuple[Box, ...]:
        return (self.l2, self.l1, *(shape for approach in self.approaches
                                    for shape in (approach.transfer, approach.ramp, *approach.steps)))

    def reference_tower(self) -> Box:
        """默认相机和覆盖率扫描使用 L2 西北角的塔。"""
        return max(self.towers, key=lambda tower: (tower.z0, tower.x0, tower.y0))

    def closest_tower(self, point) -> tuple:
        """返回 ``(名字, 距离, Box)``：离给定点最近的塔。"""
        p = np.asarray(point, np.float64)[:2]
        best = None
        for tower in self.towers:
            c = np.array([(tower.x0 + tower.x1) / 2, (tower.y0 + tower.y1) / 2])
            d = float(np.hypot(*(c - p)))
            if best is None or d < best[1]:
                best = (tower.name, d, tower)
        return best


@dataclass
class Camera:
    """一台相机：位置 + 朝向 + 视场。

    ``height`` 是相对安装基准 ``ground_z`` 的高度，缺省基准为 L1 面（600 mm）。
    改变 X、Y 不移动该基准；相对当前位置台面的高度用 z 减去台面 Z 计算。
    """

    x: float = 0.0
    y: float = -2200.0
    height: float = 500.0
    yaw_deg: float = 90.0
    pitch_deg: float = 0.0
    fov_v_deg: float = DEFAULT_FOV_V
    aspect: float = DEFAULT_ASPECT
    near: float = 200.0
    far: float = 8000.0
    ground_z: float = L1_TOP_Z
    label: str = "cam"

    # ---- 基本量
    @property
    def z(self) -> float:
        return float(self.ground_z + self.height)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], np.float64)

    @property
    def fov_h_deg(self) -> float:
        return math.degrees(2.0 * math.atan(math.tan(math.radians(self.fov_v_deg) / 2.0)
                                            * self.aspect))

    # ---- 旋转
    def rotation(self) -> np.ndarray:
        """相机→世界的旋转矩阵 R（列 = 相机 x/y/z 轴在世界系下的方向）。"""
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        # 水平朝向：yaw=0 → +x
        fwd = np.array([math.cos(yaw) * math.cos(pitch),
                        math.sin(yaw) * math.cos(pitch),
                        math.sin(pitch)])
        # 右向：水平面内与 fwd 垂直
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        up = np.cross(right, fwd)
        return np.column_stack([right, up, fwd]).astype(np.float64)

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        """世界点 → 相机坐标（z 向前）。"""
        pts = np.atleast_2d(np.asarray(points, np.float64))
        rot = self.rotation()
        return (pts - self.position) @ rot

    def project(self, points: np.ndarray) -> tuple:
        """世界点 → 像素坐标 + 是否落在画面内（含近远裁剪与视场角）。

        ``ok`` 同时检查三件事：z 在近远平面之间、横向角度在 fov_h 内、纵向在 fov_v 内。
        只做近远裁剪会让"画面外"的点也被判成可见——这是最容易写错的一处。
        """
        cam = self.to_camera(points)
        z = cam[:, 2]
        tan_v = math.tan(math.radians(self.fov_v_deg) / 2.0)
        tan_h = tan_v * self.aspect
        ok = ((z > self.near) & (z < self.far)
              & (np.abs(cam[:, 0]) <= tan_h * z)
              & (np.abs(cam[:, 1]) <= tan_v * z))
        return self.image_points(cam, self.image_size), ok

    @property
    def image_size(self) -> tuple[int, int]:
        return round(CAMERA_IMAGE_HEIGHT * self.aspect), CAMERA_IMAGE_HEIGHT

    def image_points(self, camera_points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """将相机局部坐标投影到给定尺寸的像素平面。"""
        width, height = size
        depth = camera_points[:, 2]
        safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        focal = (height / 2) / math.tan(math.radians(self.fov_v_deg) / 2)
        return np.column_stack((width / 2 + focal * camera_points[:, 0] / safe,
                                height / 2 - focal * camera_points[:, 1] / safe))

    def frustum_planes(self) -> tuple[np.ndarray, np.ndarray]:
        tan_v = math.tan(math.radians(self.fov_v_deg) / 2)
        tan_h = tan_v * self.aspect
        normals = np.array([(0, 0, 1), (0, 0, -1), (1, 0, tan_h), (-1, 0, tan_h),
                            (0, 1, tan_v), (0, -1, tan_v)])
        return normals, np.array([-self.near, self.far, 0.0, 0.0, 0.0, 0.0])

    def frustum_points(self, depth: float) -> np.ndarray:
        """在给定距离处，视场矩形四角的世界坐标（用于画视锥）。"""
        half_v = math.tan(math.radians(self.fov_v_deg) / 2.0) * depth
        half_h = half_v * self.aspect
        rot = self.rotation()
        center = self.position + rot[:, 2] * depth
        return np.array([
            center + rot[:, 0] * s * half_h + rot[:, 1] * t * half_v
            for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ])


def _ray_box_hit(origin: np.ndarray, direction: np.ndarray, box: Box,
                 t_max: float) -> float | None:
    """射线与轴对齐盒或坡道的最近交点参数 t（没有交点返回 None）。

    先求包围盒区间，再按坡面裁剪。``direction`` 需已归一化。
    """
    t_near, t_far = -np.inf, np.inf
    lows = np.array([box.x0, box.y0, box.z0], np.float64)
    highs = np.array([box.x1, box.y1, box.z1], np.float64)
    for axis in range(3):
        d = direction[axis]
        if abs(d) < 1e-12:
            if origin[axis] < lows[axis] or origin[axis] > highs[axis]:
                return None
            continue
        t1 = (lows[axis] - origin[axis]) / d
        t2 = (highs[axis] - origin[axis]) / d
        if t1 > t2:
            t1, t2 = t2, t1
        t_near = max(t_near, t1)
        t_far = min(t_far, t2)
        if t_near > t_far:
            return None
    if isinstance(box, Ramp):
        gap = box.top_at(origin[0], origin[1]) - origin[2]
        rate = -box.slope * direction[0] - direction[2]
        if abs(rate) < 1e-12:
            if gap < 0:
                return None
        elif rate > 0:
            t_near = max(t_near, -gap / rate)
        else:
            t_far = min(t_far, -gap / rate)
    if t_far <= 1e-9 or t_near > min(t_far, t_max):
        return None
    return max(t_near, 0.0)


def visible_points(camera: Camera, points: np.ndarray, occluders: list,
                   eps: float = 30.0) -> np.ndarray:
    """逐点判断"在视场内 且 未被遮挡"。

    ``eps`` 是"离遮挡物太近就算被挡"的容差（mm）——贴在 L2 边上的塔顶会被这里判成
    被挡，与真实成像一致。
    """
    pts = np.atleast_2d(np.asarray(points, np.float64))
    _, in_frustum = camera.project(pts)
    out = np.zeros(len(pts), bool)
    origin = camera.position
    for i, p in enumerate(pts):
        if not in_frustum[i]:
            continue
        delta = p - origin
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6:
            out[i] = True
            continue
        direction = delta / dist
        blocked = False
        for box in occluders:
            t = _ray_box_hit(origin, direction, box, dist - eps)
            if t is not None:
                blocked = True
                break
        out[i] = not blocked
    return out


def tower_layers(tower: Box) -> list[tuple[str, Box]]:
    """把塔拆成 3 层（土块1 / 土块2 / 天空块）。"""
    z0 = tower.z0
    z1, z2 = z0 + BLOCK_SOIL, z0 + 2 * BLOCK_SOIL
    cx, cy = (tower.x0 + tower.x1) / 2, (tower.y0 + tower.y1) / 2
    half_sky = BLOCK_SKY / 2
    return [
        ("土块1", Box(f"{tower.name}-0", tower.x0, tower.x1, tower.y0, tower.y1, z0, z1)),
        ("土块2", Box(f"{tower.name}-1", tower.x0, tower.x1, tower.y0, tower.y1, z1, z2)),
        ("天空块", Box(f"{tower.name}-2", cx - half_sky, cx + half_sky,
                    cy - half_sky, cy + half_sky, z2, z2 + BLOCK_SKY)),
    ]


def clip_polygon(polygon: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """保留到裁剪边界的有符号距离非负的一侧；适用于 2D/3D 凸多边形。"""
    inside = distances >= 0
    if np.all(inside):
        return polygon
    if not np.any(inside):
        return polygon[:0]
    clipped = []
    for i, point in enumerate(polygon):
        previous = i - 1
        if inside[previous] != inside[i]:
            t = distances[previous] / (distances[previous] - distances[i])
            clipped.append(polygon[previous] + t * (point - polygon[previous]))
        if inside[i]:
            clipped.append(point)
    return np.asarray(clipped)


def clip_camera_face(face: np.ndarray, normals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    for normal, offset in zip(normals, offsets):
        face = clip_polygon(face, face @ normal + offset)
        if len(face) < 3:
            break
    return face


def _image_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x, y = polygon.T
    return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """逆时针凸包，用于求遮挡盒在像平面上的轮廓。"""
    ordered = sorted(set(map(tuple, points)))
    if len(ordered) < 3:
        return np.asarray(ordered)

    def chain(vertices):
        hull = []
        for c in vertices:
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]):
                    break
                hull.pop()
            hull.append(c)
        return hull

    return np.asarray(chain(ordered)[:-1] + chain(reversed(ordered))[:-1])


def _box_shadow(bounds: np.ndarray, origin: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """投影盒子在相机前方的部分，包含其棱与投影近零深度平面的交点。"""
    corners = (bounds[_CORNER_SIDES, _AXES] - origin) @ rotation
    # 近裁剪面以前的物体仍能挡住光线。用接近零的正深度避免除以零。
    distances = corners[:, 2] - 1e-3
    points = list(corners[distances >= 0])
    for a, b in BOX_EDGES:
        if (distances[a] >= 0) != (distances[b] >= 0):
            t = distances[a] / (distances[a] - distances[b])
            points.append(corners[a] + t * (corners[b] - corners[a]))
    if len(points) < 3:
        return np.empty((0, 2))
    vertices = np.asarray(points)
    return _convex_hull(vertices[:, :2] / vertices[:, 2, None])


def _ramp_shadow(ramp: Ramp, axis: int, side: int, boundary: float,
                 origin: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    portions = []
    sign = 1 if side else -1
    for face in ramp.faces():
        before_target = clip_polygon(face, sign * (face[:, axis] - boundary))
        local = (before_target - origin) @ rotation
        front = clip_polygon(local, local[:, 2] - 1e-3)
        if len(front):
            portions.append(front[:, :2] / front[:, 2, None])
    return _convex_hull(np.vstack(portions)) if portions else np.empty((0, 2))


def _subtract_shadow(polygon: np.ndarray, shadow: np.ndarray) -> list[np.ndarray]:
    """沿遮挡轮廓的边逐步收窄内侧，留下所有在轮廓外的可见碎片。"""
    fragments = []
    for i, a in enumerate(shadow):
        dx, dy = shadow[(i + 1) % len(shadow)] - a
        offsets = polygon - a
        distances = dx * offsets[:, 1] - dy * offsets[:, 0]
        outside = clip_polygon(polygon, -distances)
        if _image_area(outside) > _MIN_IMAGE_AREA:
            fragments.append(outside)
        polygon = clip_polygon(polygon, distances)
        if _image_area(polygon) <= _MIN_IMAGE_AREA:
            break
    return fragments


def visible_block_surfaces(camera: Camera, blocks: list[Box],
                           occluders: tuple[Box, ...]) -> VisibleSurfaces:
    """求每个方块实际入镜的表面区域；所有方块互为遮挡物。"""
    origin, rotation = camera.position, camera.rotation()
    normals, offsets = camera.frustum_planes()
    offsets[:2] -= 1e-7
    blockers = [(box, box.bounds()) for box in (*occluders, *blocks)]
    visible: VisibleSurfaces = {}

    for box in blocks:
        bounds = box.bounds()
        corners = (box.corners() - origin) @ rotation
        for face_index, (axis, side, indices) in enumerate(BOX_FACES):
            boundary = bounds[side, axis]
            if (origin[axis] - boundary) * (1 if side else -1) <= 0:
                continue
            face = clip_camera_face(corners[list(indices)], normals, offsets)
            if len(face) < 3:
                continue
            image = face[:, :2] / face[:, 2, None]
            if _image_area(image) <= _MIN_IMAGE_AREA:
                continue

            fragments = [image]
            image_min, image_max = image.min(axis=0), image.max(axis=0)
            for blocker, blocker_bounds in blockers:
                if blocker == box:
                    continue
                # 在目标面与相机同侧的部分，沿任意投影射线都比该面更近。
                near_part = blocker_bounds.copy()
                if side:
                    near_part[0, axis] = max(near_part[0, axis], boundary)
                else:
                    near_part[1, axis] = min(near_part[1, axis], boundary)
                if near_part[0, axis] >= near_part[1, axis]:
                    continue
                if isinstance(blocker, Ramp):
                    shadow = _ramp_shadow(blocker, axis, side, boundary, origin, rotation)
                else:
                    shadow = _box_shadow(near_part, origin, rotation)
                if (len(shadow) < 3 or np.any(shadow.max(axis=0) <= image_min)
                        or np.any(shadow.min(axis=0) >= image_max)):
                    continue
                fragments = [part for fragment in fragments
                             for part in _subtract_shadow(fragment, shadow)]
                if not fragments:
                    break
            if fragments:
                # 沿像平面上的每条射线回到该方块表面，供观察视角绘制。
                surfaces = []
                for fragment in fragments:
                    rays = np.column_stack([fragment, np.ones(len(fragment))]) @ rotation.T
                    depths = (boundary - origin[axis]) / rays[:, axis]
                    polygon = origin + depths[:, None] * rays
                    polygon[:, axis] = boundary
                    surfaces.append(polygon)
                visible[box, face_index] = surfaces
    return visible


def tower_point_masks(camera: Camera, tower: Box, field: Field,
                      grid: int = 0) -> dict:
    """逐点可见掩码（布尔数组），按层返回。

    多台相机求**并集**时必须用这个：``pi`` 与 ``pj`` 各自漏掉的是不同部位，
    按"每层比例取 max"会把并集算小（实测差 12 个百分点）。
    """
    return {name: visible_points(camera, layer.sample_points(grid), field.occluders)
            for name, layer in tower_layers(tower)}


def tower_visibility(camera: Camera, tower: Box, field: Field, grid: int = 0) -> dict:
    """一座塔在给定相机下的可见情况。

    返回 ``{"fraction": 0~1, "by_layer": {...}, "points": N, "in_frame": N}``。
    逐层判断更有用：近距离时常常"看得到上半截、看不到塔基"。
    """
    masks = tower_point_masks(camera, tower, field, grid)
    total_hit = int(sum(int(m.sum()) for m in masks.values()))
    total_pts = int(sum(len(m) for m in masks.values()))
    return {
        "fraction": round(total_hit / max(total_pts, 1), 3),
        "by_layer": {k: round(float(m.mean()), 3) for k, m in masks.items()},
        "points": total_pts,
        "in_frame": total_hit,
    }


def tower_union_visibility(cameras: list[Camera], tower: Box, field: Field,
                           grid: int = 0) -> dict:
    """多台相机的**逐点并集**可见性（真正回答"这套配置能不能看全塔"）。"""
    if not cameras:
        return {"fraction": 0.0, "by_layer": {}, "points": 0, "in_frame": 0}
    masks = [tower_point_masks(cam, tower, field, grid) for cam in cameras]
    keys = list(masks[0])
    union = {k: np.any([m[k] for m in masks], axis=0) for k in keys}
    total_hit = int(sum(int(u.sum()) for u in union.values()))
    total_pts = int(sum(len(u) for u in union.values()))
    return {
        "fraction": round(total_hit / max(total_pts, 1), 3),
        "by_layer": {k: round(float(u.mean()), 3) for k, u in union.items()},
        "points": total_pts,
        "in_frame": total_hit,
    }


if __name__ == "__main__":
    # 自检：按推荐安装（下 500/0°、上 600/+29.7°）在 0.5 m / 1.0 m / 2.0 m 处看角塔
    f = Field()
    target = f.reference_tower()
    cx = (target.x0 + target.x1) / 2
    cy = (target.y0 + target.y1) / 2
    print(f"场地塔位 {list(f.build_positions())}")
    for dist in (0.5, 0.8, 1.0, 2.0, 3.0):
        # 沿对角线方向退到指定距离
        d = dist * 1000.0 / math.sqrt(2.0)
        cam = Camera(x=cx + d, y=cy + d, height=500.0, yaw_deg=225.0, pitch_deg=0.0)
        info = tower_visibility(cam, target, f)
        print(f"  距离 {dist:.1f} m  单相机 0° 可见 {info['fraction']*100:5.1f}%  {info['by_layer']}")
