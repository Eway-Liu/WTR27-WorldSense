"""ABU Robocon 2027 场地几何 + 相机视锥覆盖判定（纯 numpy，无 GUI）。

包括场地和方块几何、逐块可见性，以及用于估计全塔能否入镜的采样覆盖率。

坐标系（**场地坐标系**，单位 mm）
--------------------------------
    x   正北
    y   正西
    z   向上（地面 z=0）
原点取场地中心，与任务规划用的坐标一致。

场地参数来源：`../规则V3.md` 第 2 章术语表、附录 1（颜色）和附录 3（尺寸）
    地面区域   11000 × 11000
    第1层 L1   6000 × 6000，高出地面 600，四周 50 厚、50 高围栏（传递区处开口）
    第2层 L2   3000 × 3000，高出 L1 300（即离地 900）
    建造位     500 × 500，L1 六处、L2 四处，编号见 worldsense/field_layout.py
    塔         塔基(350) + 中段(350) + 塔顶(200)，每层可为空，颜色可选
    中央基座   L2 中央，∅270，高 800
    五色石基座 地面第二公共区中央，∅270，高 500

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

from worldsense.field import BLUE, PEDESTAL_HEIGHT, PEDESTAL_R, RED, SITE, SITES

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
BUILD_BOX_SIZE = SITE
BLOCK_SOIL = 350.0
BLOCK_SKY = 200.0
TOWER_HEIGHT = 2 * BLOCK_SOIL + BLOCK_SKY      # 900
FIELD_HALF = GROUND_SIZE / 2
FENCE_THICKNESS = 50.0
L1_FENCE_HEIGHT = 50.0
CENTRAL_PEDESTAL_HEIGHT = PEDESTAL_HEIGHT       # 800
STONE_PEDESTAL_HEIGHT = 500.0
PEDESTAL_DIAMETER = 2 * PEDESTAL_R              # 270
PUBLIC_ZONE_CENTER_X = (L1_SIZE / 2 + FIELD_HALF) / 2   # 地面公共区居中于场地围栏和 L1 之间
DECAL_LIFT = 0.5   # 地面标线抬高的距离，避免与台面深度冲突

# 规则附录 1 的颜色（R, G, B）
RULE_COLORS = {
    "地面区(红)": (240, 210, 210), "地面区(蓝)": (170, 210, 230),
    "地面公共区": (245, 240, 200), "地面公共区(空)": (190, 190, 185),
    "启动/重试区(红)": (223, 34, 34), "启动/重试区(蓝)": (50, 0, 255),
    "储存区(红)": (245, 170, 60), "储存区(蓝)": (60, 170, 245),
    "五色石基座": (100, 62, 0),
    "阶梯(红)": (235, 180, 160), "阶梯(蓝)": (150, 215, 220),
    "坡道(红)": (200, 150, 140), "坡道(蓝)": (130, 180, 200),
    "L1 区(红)": (235, 180, 160), "L1 区(蓝)": (150, 215, 220),
    "建塔处": (40, 100, 50), "L1 公共区": (245, 240, 200),
    "传递区(红)": (245, 170, 60), "传递区(蓝)": (60, 170, 245),
    "L1 重试区(红)": (223, 34, 34), "L1 重试区(蓝)": (50, 0, 255),
    "L1 围栏": (190, 190, 185), "L2 区": (190, 190, 185), "中央基座": (100, 62, 0),
    "塔基/中段(红)": (223, 34, 34), "塔基/中段(蓝)": (50, 0, 255),
}
TEAM_BLOCK_COLORS = {RED: RULE_COLORS["塔基/中段(红)"], BLUE: RULE_COLORS["塔基/中段(蓝)"]}
TEAM_LETTERS = {RED: "红", BLUE: "蓝"}

# 塔顶朝向：红面朝上、蓝面朝上、侧面朝上（半红半蓝，两队都不得分）
TOP_RED, TOP_BLUE, TOP_SIDE = "red", "blue", "side"
TOP_STATES = (TOP_RED, TOP_BLUE, TOP_SIDE)
TOP_LABELS = {None: "无", TOP_RED: "红面朝上", TOP_BLUE: "蓝面朝上", TOP_SIDE: "侧面朝上"}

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

    def extra_planes(self) -> tuple:
        """包围盒之外的约束平面 ``n·p <= h``，非长方体的凸形状用来裁剪射线。"""
        return ()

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
        for u in us:
            for v in us:
                pts.append((self.x0 + (self.x1 - self.x0) * u,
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

    def extra_planes(self) -> tuple:
        return ((np.array([self.slope, 0.0, 1.0]), self.z1 + self.x0 * self.slope),)


@dataclass(frozen=True)
class Prism(Box):
    """竖直的正多棱柱，内接于包围盒，用来近似圆柱形基座。"""

    sides: int = 16

    def _polygon(self) -> np.ndarray:
        cx, cy = (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2
        radius = (self.x1 - self.x0) / 2
        angles = np.arange(self.sides) * 2 * math.pi / self.sides
        return np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)])

    def corners(self) -> np.ndarray:
        ring = self._polygon()
        low = np.column_stack([ring, np.full(len(ring), self.z0)])
        high = np.column_stack([ring, np.full(len(ring), self.z1)])
        return np.vstack([low, high])

    def faces(self) -> list[np.ndarray]:
        points, n = self.corners(), self.sides
        sides = [points[[i, (i + 1) % n, n + (i + 1) % n, n + i]] for i in range(n)]
        return [points[n:], points[:n][::-1], *sides]

    def extra_planes(self) -> tuple:
        cx, cy = (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2
        apothem = (self.x1 - self.x0) / 2 * math.cos(math.pi / self.sides)
        planes = []
        for i in range(self.sides):
            angle = (i + 0.5) * 2 * math.pi / self.sides
            normal = np.array([math.cos(angle), math.sin(angle), 0.0])
            planes.append((normal, apothem + normal[0] * cx + normal[1] * cy))
        return tuple(planes)


@dataclass(frozen=True)
class ColoredBox(Box):
    """带颜色的方块（塔基、中段或半个塔顶）。``label`` 为层名。"""

    color: tuple[int, int, int] = (0, 0, 0)
    label: str = ""


@dataclass(frozen=True)
class TowerState:
    """一个建塔处的状态：``blocks`` 自下而上为塔基、中段的队伍（RED/BLUE，最多 2 个），
    ``top`` 为塔顶朝向（None 或 TOP_STATES 之一），塔顶放在已有方块的最上面。"""

    blocks: tuple[int, ...] = ()
    top: str | None = None

    def __post_init__(self):
        if len(self.blocks) > 2 or any(team not in (RED, BLUE) for team in self.blocks):
            raise ValueError(f"塔基/中段最多两个，且只能是红或蓝：{self.blocks}")
        if self.top is not None and self.top not in TOP_STATES:
            raise ValueError(f"塔顶朝向只能是 {TOP_STATES}：{self.top}")

    @property
    def height(self) -> float:
        return len(self.blocks) * BLOCK_SOIL + (BLOCK_SKY if self.top else 0.0)

    def describe(self) -> str:
        blocks = "".join(TEAM_LETTERS[team] for team in self.blocks) or "空"
        return blocks + (f" + 塔顶{TOP_LABELS[self.top]}" if self.top else "")


@dataclass(frozen=True)
class TowerBox(Box):
    """一个建塔处的整塔包围盒。空塔位高度为 0。"""

    site: int = -1
    state: TowerState = TowerState()


def default_tower_state(site) -> TowerState:
    """满塔：专属区用本队颜色，公共区按西红东蓝、北红南蓝着色。"""
    if site.owner is not None:
        team = site.owner
    elif site.level == 2:
        team = RED if site.y > 0 else BLUE
    else:
        team = RED if site.x > 0 else BLUE
    return TowerState((team, team), TOP_RED if team == RED else TOP_BLUE)


def parse_tower_states(text: str) -> dict[int, TowerState]:
    """解析 ``"3=RB/r,7=R,0=,all=RR/b"``：大写 R/B 为自下而上的塔基、中段，
    ``/`` 后小写 r/b/s 为塔顶红面朝上、蓝面朝上、侧面朝上；``=`` 后留空为空塔位。"""
    teams = {"R": RED, "B": BLUE}
    tops = {"r": TOP_RED, "b": TOP_BLUE, "s": TOP_SIDE}
    states: dict[int, TowerState] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        key, sep, spec = item.partition("=")
        blocks, _, top = spec.strip().partition("/")
        if not sep or any(c not in teams for c in blocks) or (top and top not in tops):
            raise ValueError(f"无法解析塔状态 {item!r}")
        state = TowerState(tuple(teams[c] for c in blocks), tops.get(top) if top else None)
        ids = [site.id for site in SITES] if key.strip() == "all" else [int(key)]
        for site_id in ids:
            if not 0 <= site_id < len(SITES):
                raise ValueError(f"没有 {site_id} 号建塔处")
            states[site_id] = state
    return states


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
    tower_states: dict[int, TowerState] = field(default_factory=dict)
    approaches: tuple[Approach, ...] = field(init=False)
    obstacles: tuple[Box, ...] = field(init=False)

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
        self.obstacles = (self._pedestal("中央基座", 0.0, 0.0, self.l2.z1, CENTRAL_PEDESTAL_HEIGHT),
                          self._pedestal("五色石基座", PUBLIC_ZONE_CENTER_X, 0.0, 0.0,
                                         STONE_PEDESTAL_HEIGHT),
                          *self._l1_fence())
        self.tower_states = {site.id: self.tower_states.get(site.id, default_tower_state(site))
                             for site in SITES}

    @staticmethod
    def _pedestal(name, x, y, z0, height) -> Prism:
        r = PEDESTAL_DIAMETER / 2
        return Prism(name, x - r, x + r, y - r, y + r, z0, z0 + height)

    def _l1_fence(self) -> list[Box]:
        """L1 外围 50 厚、50 高的围栏，含在 6000 内；东西两侧在传递区处开口。"""
        h, t = L1_SIZE / 2, FENCE_THICKNESS
        z0, z1 = self.l1.z1, self.l1.z1 + L1_FENCE_HEIGHT
        transfer = self.approaches[0].transfer
        walls = [Box("L1 围栏 北", h - t, h, -h, h, z0, z1), Box("L1 围栏 南", -h, -h + t, -h, h, z0, z1)]
        for side, y0, y1 in (("西", h - t, h), ("东", -h, -h + t)):
            walls += [Box(f"L1 围栏 {side}南", -h + t, transfer.x0, y0, y1, z0, z1),
                      Box(f"L1 围栏 {side}北", transfer.x1, h - t, y0, y1, z0, z1)]
        return walls

    @staticmethod
    def build_positions() -> dict[int, tuple[float, float]]:
        """返回场地塔位编号和对应的 (X, Y) 中心。"""
        return {site.id: (site.x, site.y) for site in SITES}

    def set_tower(self, site_id: int, state: TowerState):
        if site_id not in self.tower_states:
            raise ValueError(f"没有 {site_id} 号建塔处")
        self.tower_states[site_id] = state

    @property
    def towers(self) -> list[TowerBox]:
        """每个建塔处一个包围盒（按编号），高度随塔的状态变化。"""
        half_block = BLOCK_SOIL / 2
        towers = []
        for site_id, (x, y) in self.build_positions().items():
            platform = self.platform_at(x, y)
            state = self.tower_states[site_id]
            towers.append(TowerBox(f"{platform.name} #{site_id}", x - half_block, x + half_block,
                                   y - half_block, y + half_block, platform.z1,
                                   platform.z1 + state.height, site=site_id, state=state))
        return towers

    def blocks(self) -> list[ColoredBox]:
        """所有塔的全部方块（塔顶拆成红、蓝两半）。"""
        return [layer for tower in self.towers for _, layer in tower_layers(tower)]

    def platform_at(self, x: float, y: float) -> Box:
        """按平面位置选最高的表面；场地平台外以地面为基准。"""
        surfaces = (shape for shape in self.terrain
                    if shape.x0 <= x <= shape.x1 and shape.y0 <= y <= shape.y1)
        return max(surfaces, key=lambda shape: shape.top_at(x, y), default=self.ground)

    @property
    def terrain(self) -> tuple[Box, ...]:
        """可以站立的台面：L2、L1 和两侧过渡设施。"""
        return (self.l2, self.l1, *(shape for approach in self.approaches
                                    for shape in (approach.transfer, approach.ramp, *approach.steps)))

    @property
    def occluders(self) -> tuple[Box, ...]:
        """遮挡视线的场地结构：台面、过渡设施、基座和 L1 围栏（不含塔）。"""
        return (*self.terrain, *self.obstacles)

    def reference_tower(self) -> Box:
        """默认相机和覆盖率扫描使用 L2 西北角的塔。"""
        return max(self.towers, key=lambda tower: (tower.z0, tower.x0, tower.y0))

    def closest_tower(self, point) -> tuple:
        """返回 ``(名字, 距离, Box)``：离给定点最近的塔。"""
        p = np.asarray(point, np.float64)[:2]
        best = None
        for tower in self.towers:  # 空塔位也参与，便于把相机对准空建塔处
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


def _rect(x0, x1, y0, y1, z) -> np.ndarray:
    return np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], np.float64)


def field_paint(field: Field):
    """按规则附录 1 给场地着色。

    返回 ``(solids, decals)``：``solids`` 为 ``[(形状, 颜色)]``，即台面、过渡设施、基座和围栏的整体颜色；
    ``decals`` 为 ``[(多边形, 颜色, 所在形状)]``，即画在地面、L1、L2 顶面上的分区，
    多边形略高于所在表面以免深度冲突。
    """
    c = RULE_COLORS
    solids = [(field.l1, c["L1 围栏"]), (field.l2, c["L2 区"])]
    for approach, team in zip(field.approaches, ("红", "蓝")):
        solids.append((approach.ramp, c[f"坡道({team})"]))
        solids.append((approach.transfer, c[f"传递区({team})"]))
        solids.extend((step, c[f"阶梯({team})"]) for step in approach.steps)
    for shape in field.obstacles:
        solids.append((shape, c[shape.name] if shape.name in c else c["L1 围栏"]))

    decals = []
    ground, l1, l2 = field.ground, field.l1, field.l2
    fh, lh = FIELD_HALF, L1_SIZE / 2
    # 两层：半场底色抬高 DECAL_LIFT，其上的分区再抬高一次
    base_g, base_1 = ground.z1 + DECAL_LIFT, l1.z1 + DECAL_LIFT
    zg, z1, z2 = base_g + DECAL_LIFT, base_1 + DECAL_LIFT, l2.z1 + DECAL_LIFT
    pub = PUBLIC_ZONE_CENTER_X
    decals += [(_rect(-fh, fh, 0, fh, base_g), c["地面区(红)"], ground),
               (_rect(-fh, fh, -fh, 0, base_g), c["地面区(蓝)"], ground),
               (_rect(-pub - 600, -pub + 600, -600, 600, zg), c["地面公共区"], ground),
               (_rect(pub - 500, pub + 500, -500, 500, zg), c["地面公共区(空)"], ground)]
    for sign, team in ((1, "红"), (-1, "蓝")):
        # 启动/重试区：西南、东南角各两块 700 × 700，间隔 100
        for y0 in (fh - 700, fh - 1500):
            ys = sorted((sign * y0, sign * (y0 + 700)))
            decals.append((_rect(-fh, -fh + 700, *ys, zg), c[f"启动/重试区({team})"], ground))
        # 储存区：西北、东北角 1000（X）× 2000（Y）
        ys = sorted((sign * (fh - 2000), sign * fh))
        decals.append((_rect(fh - 1000, fh, *ys, zg), c[f"储存区({team})"], ground))
        ys = sorted((0, sign * lh))
        decals.append((_rect(-lh, lh, *ys, base_1), c[f"L1 区({team})"], l1))
        # L1 重试区：北侧 700 × 700，与角上建塔处间隔 270
        inner = lh - FENCE_THICKNESS
        edge = inner - BUILD_BOX_SIZE - 270
        ys = sorted((sign * edge, sign * (edge - 700)))
        decals.append((_rect(inner - 700, inner, *ys, z1), c[f"L1 重试区({team})"], l1))
    for sign in (1, -1):  # L1 公共区：南北两块 1000（Y）× 750（X）
        xs = sorted((sign * (lh - FENCE_THICKNESS - 750), sign * (lh - FENCE_THICKNESS)))
        decals.append((_rect(*xs, -500, 500, z1), c["L1 公共区"], l1))
    half = BUILD_BOX_SIZE / 2
    for site in SITES:
        support, z = (l2, z2) if site.level == 2 else (l1, z1)
        decals.append((_rect(site.x - half, site.x + half, site.y - half, site.y + half, z),
                       c["建塔处"], support))
    return solids, decals


def _ray_box_hit(origin: np.ndarray, direction: np.ndarray, box: Box,
                 t_max: float) -> float | None:
    """射线与轴对齐盒、坡道或棱柱的最近交点参数 t（没有交点返回 None）。

    先求包围盒区间，再按 ``extra_planes`` 的坡面或侧面裁剪。``direction`` 需已归一化。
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
    for normal, offset in box.extra_planes():
        gap = offset - normal @ origin
        rate = normal @ direction
        if abs(rate) < 1e-12:
            if gap < 0:
                return None
        elif rate > 0:
            t_far = min(t_far, gap / rate)
        else:
            t_near = max(t_near, gap / rate)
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


def tower_layers(tower: Box) -> list[tuple[str, ColoredBox]]:
    """按塔的状态拆成方块：塔基、中段（350）和塔顶（200，拆成红、蓝两半）。

    塔顶按规则是"顶面、底面一红一蓝，四个侧面半红半蓝"，等价于被中截面分成红蓝两半的立方体。
    红面朝上：上半红、下半蓝；蓝面朝上反之；侧面朝上时沿 Y 分成西红、东蓝两半。
    """
    state = getattr(tower, "state", None) or TowerState((RED, RED), TOP_RED)
    cx, cy = (tower.x0 + tower.x1) / 2, (tower.y0 + tower.y1) / 2
    half, half_sky = BLOCK_SOIL / 2, BLOCK_SKY / 2
    z = tower.z0
    layers = []
    for label, team in zip(("塔基", "中段"), state.blocks):
        layers.append((label, ColoredBox(f"{tower.name}-{label}", cx - half, cx + half, cy - half,
                                         cy + half, z, z + BLOCK_SOIL, TEAM_BLOCK_COLORS[team], label)))
        z += BLOCK_SOIL
    if state.top is not None:
        x0, x1, y0, y1 = cx - half_sky, cx + half_sky, cy - half_sky, cy + half_sky
        red, blue = TEAM_BLOCK_COLORS[RED], TEAM_BLOCK_COLORS[BLUE]
        if state.top == TOP_SIDE:
            halves = ((red, (x0, x1, cy, y1, z, z + BLOCK_SKY)), (blue, (x0, x1, y0, cy, z, z + BLOCK_SKY)))
        else:
            up, down = (red, blue) if state.top == TOP_RED else (blue, red)
            halves = ((up, (x0, x1, y0, y1, z + half_sky, z + BLOCK_SKY)),
                      (down, (x0, x1, y0, y1, z, z + half_sky)))
        for color, bounds in halves:
            part = "红" if color == red else "蓝"
            layers.append(("塔顶", ColoredBox(f"{tower.name}-塔顶{part}", *bounds, color, "塔顶")))
    return layers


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


def _polyhedron_shadow(shape: Box, axis: int, side: int, boundary: float,
                       origin: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """凸多面体（坡道、棱柱）在目标面靠相机一侧部分的投影轮廓。"""
    portions = []
    sign = 1 if side else -1
    for face in shape.faces():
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
                if isinstance(blocker, (Ramp, Prism)):
                    shadow = _polyhedron_shadow(blocker, axis, side, boundary, origin, rotation)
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
    parts: dict[str, list[Box]] = {}
    for name, layer in tower_layers(tower):
        parts.setdefault(name, []).append(layer)
    masks = {}
    for name, boxes in parts.items():
        # 塔顶的红蓝两半按整块采样，与塔基、中段的采样点数一致
        bounds = np.array([box.bounds() for box in boxes])
        whole = Box(name, *np.ravel(np.column_stack([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)])))
        masks[name] = visible_points(camera, whole.sample_points(grid), field.occluders)
    return masks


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
    if not keys:
        return {"fraction": 0.0, "by_layer": {}, "points": 0, "in_frame": 0}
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
