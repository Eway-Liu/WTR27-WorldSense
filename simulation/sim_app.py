"""相机视场仿真器（pygame 交互 + 无头截图）。

    python sim_app.py
    python sim_app.py --cameras 4 --shot out.png --view 3200,160,28
    python sim_app.py --towers "all=,3=RB/r,7=R"     # 指定塔的状态
"""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

try:
    import pygame
except ImportError:                                  # pragma: no cover
    print("需要 pygame：本仓库 venv 里已自带（pygame 2.6.1）", file=sys.stderr)
    raise

# 支持从 simulation 目录直接运行脚本（任务 2 统一处理）。
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from simulation.camera_frame import render_camera_frame
from simulation.sim_field import (BLUE, BOX_EDGES, BOX_FACES, L1_TOP_Z, RED, SITES, TEAM_BLOCK_COLORS, TOP_LABELS,
                       TOP_STATES, Box, Camera, Field, TowerState, VisibleSurfaces, clip_polygon,
                       default_tower_state, field_paint, parse_tower_states, tower_union_visibility,
                       tower_visibility, visible_block_surfaces)
from simulation.fonts import font_path

WIDTH, HEIGHT = 1400, 900
SCENE_WIDTH = 920
VIEW_CENTER_Y = 545
VIEW_PROJECTION_HEIGHT = HEIGHT * 0.78
PREVIEW_RECT = pygame.Rect(SCENE_WIDTH + 16, 78, WIDTH - SCENE_WIDTH - 32, 252)
CAPTURE_DIR = Path(__file__).with_name("captures")
FPS = 60
FRUSTUM_DEPTH = 900.0
MAX_CAMERAS = 4
POSE_REPEAT_DELAY_MS = 250
POSE_REPEAT_INTERVAL_MS = 40

# 配色
C_BG = (18, 22, 30)
C_GROUND = (44, 52, 66)        # 场地围栏外
C_VISIBLE = (92, 224, 130)
C_CAM = [(70, 170, 255), (255, 170, 70), (187, 144, 255), (255, 132, 189)]
C_TEXT = (222, 230, 240)
C_DIM = (150, 162, 178)
C_OK = (90, 210, 120)
C_BAD = (230, 90, 90)
C_HUD = (12, 16, 22)
C_AXES = ((255, 120, 107), (97, 220, 191), (178, 156, 255))
FACE_SHADES = (1.0, 0.62, 0.86, 0.86, 0.73, 0.73)



def _load_font(size: int = 17):
    """与对战界面共用中文字体查找（macOS / Windows / Linux）；找不到时退回 pygame 默认字体，
    此时中文会显示为方块，但不影响几何计算。"""
    path = font_path()
    if path is None:
        print("未找到中文字体，界面中文将显示为方块", file=sys.stderr)
    try:
        return pygame.font.Font(path, size)
    except (FileNotFoundError, OSError, pygame.error):
        return pygame.font.Font(None, size)


# --------------------------------------------------------------------------- #
# 视图相机（观察整个场景）
# --------------------------------------------------------------------------- #
@dataclass
class ViewCam:
    target: np.ndarray
    distance: float = 11000.0
    azimuth_deg: float = 168.0
    elevation_deg: float = 48.0
    fov_deg: float = 45.0

    @property
    def position(self) -> np.ndarray:
        az = math.radians(self.azimuth_deg)
        el = math.radians(self.elevation_deg)
        offset = np.array([math.cos(el) * math.cos(az),
                           math.cos(el) * math.sin(az),
                           math.sin(el)]) * self.distance
        return self.target + offset

    def basis(self):
        fwd = self.target - self.position
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return right, up, fwd

    def project(self, points: np.ndarray):
        """世界点 → (屏幕 x, 屏幕 y, 深度)。深度 <=0 表示在相机后面。"""
        pts = np.atleast_2d(np.asarray(points, np.float64))
        right, up, fwd = self.basis()
        rel = pts - self.position
        x = rel @ right
        y = rel @ up
        z = rel @ fwd
        f = (VIEW_PROJECTION_HEIGHT / 2.0) / math.tan(math.radians(self.fov_deg) / 2.0)
        safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
        sx = SCENE_WIDTH / 2.0 + f * x / safe
        sy = VIEW_CENTER_Y - f * y / safe
        return np.column_stack([sx, sy]), z

    def ray(self, mx: float, my: float):
        """屏幕点 → 世界射线方向（单位向量）。"""
        right, up, fwd = self.basis()
        f = (VIEW_PROJECTION_HEIGHT / 2.0) / math.tan(math.radians(self.fov_deg) / 2.0)
        dx = (mx - SCENE_WIDTH / 2.0) / f
        dy = -(my - VIEW_CENTER_Y) / f
        direction = fwd + right * dx + up * dy
        return direction / max(np.linalg.norm(direction), 1e-9)

    def project_polygon(self, points: np.ndarray) -> np.ndarray:
        """将多边形裁剪到观察相机前方，再投影到屏幕。"""
        pixels, depth = self.project(points)
        if np.all(depth >= 50):
            return pixels
        clipped = clip_polygon(points, depth - 50)
        return self.project(clipped)[0] if len(clipped) >= 3 else pixels[:0]


# --------------------------------------------------------------------------- #
# 场景与渲染
# --------------------------------------------------------------------------- #
def frustum_polys(cam: Camera) -> list[np.ndarray]:
    """视锥的 4 个侧面三角 + 远端四边形（世界坐标）。"""
    rim = cam.frustum_points(FRUSTUM_DEPTH)
    apex = cam.position
    polys = [np.array([apex, rim[i], rim[(i + 1) % 4]]) for i in range(4)]
    polys.append(rim)
    return polys


def draw_axes(surface, view: ViewCam, font):
    """从场地原点绘制 X、Y、Z 的正向箭头。"""
    origin = np.zeros(3)
    screen = surface.get_rect()
    axes = np.diag([3000.0, 3000.0, 2400.0])
    for endpoint, label, color in zip(axes, ("+X 北", "+Y 西", "+Z 上"), C_AXES):
        world = np.array([origin, endpoint])
        pixels, depth = view.project(world)
        if max(depth) < 50:
            continue
        if min(depth) < 50:
            i = int(depth[1] < 50)
            j = 1 - i
            world[i] += (world[j] - world[i]) * ((50 - depth[i]) / (depth[j] - depth[i]))
            pixels, _ = view.project(world)
        start, tip = pixels
        pygame.draw.line(surface, color, start, tip, 3)
        length = np.linalg.norm(tip - start)
        if depth[1] >= 50 and length > 1 and screen.collidepoint(tip):
            direction = (tip - start) / length
            normal = np.array([-direction[1], direction[0]])
            base = tip - 13 * direction
            pygame.draw.polygon(surface, color, [tip, base + 5 * normal, base - 5 * normal])
            text = font.render(label, True, color)
            rect = text.get_rect(center=tip + 21 * direction).clamp(screen.inflate(-12, -12))
            pygame.draw.rect(surface, C_HUD, rect.inflate(8, 2), border_radius=3)
            surface.blit(text, rect)

    pixel, depth = view.project(origin)
    if depth[0] >= 50 and screen.collidepoint(pixel[0]):
        pygame.draw.circle(surface, C_TEXT, pixel[0], 4)
        surface.blit(font.render("O", True, C_TEXT), pixel[0] + (6, 3))


def shade_color(color, shade):
    return tuple(round(channel * shade) for channel in color)


def face_shade(face: np.ndarray, shape: Box) -> float:
    """按面的朝向取明暗，长方体与 FACE_SHADES 一致：顶 1.0、底 0.62、±Y 0.86、±X 0.73。"""
    normal = np.cross(face[1] - face[0], face[2] - face[0])
    normal /= max(float(np.linalg.norm(normal)), 1e-9)
    if abs(normal[2]) > 0.5:
        return 1.0 if face[:, 2].mean() >= (shape.z0 + shape.z1) / 2 else 0.62
    return 0.73 + 0.13 * normal[1] ** 2


def shaded_faces(shape: Box, color):
    for face in shape.faces():
        yield face, shade_color(color, face_shade(face, shape))


def camera_scene_faces(field: Field, blocks: list[Box]):
    """相机画面用的全部带色表面：地面、规则分区、场地结构和方块。"""
    solids, decals = field_paint(field)
    yield field.ground.faces()[0], C_GROUND
    for polygon, color, _support in decals:
        yield polygon, color
    for shape, color in solids:
        yield from shaded_faces(shape, color)
    for block in blocks:
        for face, shade in zip(block.faces(), FACE_SHADES):
            yield face, shade_color(block.color, shade)


def draw_scene(surface, view: ViewCam, field: Field, cameras: dict[int, Camera],
               blocks: list[Box], visible: VisibleSurfaces, selected: int | None, font,
               show_axes: bool = False):
    """用画家算法绘制场地、方块和半透明视锥。"""
    items = []      # (depth, kind, payload)
    view_pos = view.position

    # 地面与地面上的规则分区
    g = field.ground
    solids, decals = field_paint(field)
    items.append((math.inf, "quad", (g.faces()[0], C_GROUND, 255)))
    for order, (polygon, color, support) in enumerate(decals):
        if support is g:
            items.append((9.5e9 - order, "quad", (polygon, color, 255)))

    # 地面网格（每 1000 mm 一条），读尺度用
    items.append((9e9, "grid", None))

    # L1 / L2：半透明 + 轮廓，免得台面把塔基盖掉；台面上的分区紧跟顶面绘制
    top_depth = {}
    for box, color in solids:
        platform = box is field.l1 or box is field.l2
        for face, shade in ((face, face_shade(face, box)) for face in box.faces()):
            d = float(np.linalg.norm(face.mean(0) - view_pos))
            if platform and shade == 1.0:
                top_depth[id(box)] = d
            items.append((d, "quad", (face, shade_color(color, shade), 120 if platform else 255)))
        if platform:
            items.append((float(np.linalg.norm(box.corners().mean(0) - view_pos)) - 1,
                          "outline", box))
    for order, (polygon, color, support) in enumerate(decals):
        if id(support) in top_depth:
            items.append((top_depth[id(support)] - 1e-3 * (order + 1), "quad", (polygon, color, 150)))

    # 塔（逐层）
    for box in blocks:
        color = box.color
        bounds = box.bounds()
        for face_index, (face, shade) in enumerate(zip(box.faces(), FACE_SHADES)):
            axis, side, _ = BOX_FACES[face_index]
            if (view_pos[axis] - bounds[side, axis]) * (1 if side else -1) <= 0:
                continue
            d = float(np.linalg.norm(face.mean(0) - view_pos)) - 1e6
            base_color = shade_color(color, shade)
            highlight_color = shade_color(C_VISIBLE, shade)
            patches = visible.get((box, face_index), ())
            items.append((d, "block_face", (face, base_color, highlight_color, patches)))

    # 视锥
    for slot, cam in cameras.items():
        color = C_CAM[slot - 1]
        polys = frustum_polys(cam)
        rim = polys[-1]
        base_depth = float(np.linalg.norm(rim.mean(0) - view_pos))
        for poly in polys:
            d = base_depth + (1 if len(poly) == 4 else 0)
            items.append((d, "quad", (poly, color, 75 if slot == selected else 48)))
        items.append((base_depth - 1, "edges", (cam, rim, color, slot == selected)))

    items.sort(key=lambda it: it[0], reverse=True)

    layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    for _depth, kind, payload in items:
        if kind == "edges":
            cam, rim, color, active = payload
            pts, z = view.project(np.vstack([rim, cam.position]))
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)):
                if z[a] > 50 and z[b] > 50:
                    pygame.draw.line(surface, color, pts[a], pts[b], 2 if active else 1)
            continue

        if kind == "grid":
            step = 1000.0
            lines = []
            for v in np.arange(g.x0, g.x1 + 1, step):
                lines.append((np.array([[v, g.y0, g.z1], [v, g.y1, g.z1]]), (70, 82, 100)))
            for v in np.arange(g.y0, g.y1 + 1, step):
                lines.append((np.array([[g.x0, v, g.z1], [g.x1, v, g.z1]]), (70, 82, 100)))
            for seg, col in lines:
                pts, z = view.project(seg)
                if np.any(z <= 50):
                    continue
                pygame.draw.line(surface, col, tuple(pts[0]), tuple(pts[1]), 1)
            continue

        if kind == "outline":
            pts, z = view.project(payload.corners())
            if np.any(z <= 50):
                continue
            for a, b in BOX_EDGES:
                pygame.draw.line(surface, (232, 226, 210),
                                 tuple(pts[a]), tuple(pts[b]), 1)
            continue

        if kind == "block_face":
            face, base_color, highlight_color, patches = payload
            poly = view.project_polygon(face)
            if len(poly) >= 3:
                pygame.draw.polygon(surface, base_color, poly)
                pygame.draw.polygon(surface, tuple(min(255, c + 26) for c in base_color), poly, 1)
                for patch in patches:
                    pixels = view.project_polygon(patch)
                    if len(pixels) >= 3:
                        pygame.draw.polygon(surface, highlight_color, pixels)
            continue

        quad, color, alpha = payload
        pts = view.project_polygon(quad)
        if len(pts) < 3:
            continue
        poly = [(float(p[0]), float(p[1])) for p in pts]
        if alpha >= 255:
            pygame.draw.polygon(surface, color, poly)
            pygame.draw.polygon(surface, tuple(min(255, c + 26) for c in color), poly, 1)
        else:
            rect = pygame.draw.polygon(layer, (*color, alpha), poly)
            surface.blit(layer, rect.topleft, rect)
            layer.fill((0, 0, 0, 0), rect)

    if show_axes:
        draw_axes(surface, view, font)

    # 编号作为操作标记绘制，避免相邻的场景物体把它盖住。
    for slot, cam in sorted(cameras.items(), key=lambda item: item[0] == selected):
        points, depth = view.project(cam.position)
        if depth[0] <= 50 or not surface.get_rect().collidepoint(points[0]):
            continue
        center = tuple(round(v) for v in points[0])
        if slot == selected:
            pygame.draw.circle(surface, C_TEXT, center, 15, 2)
        pygame.draw.circle(surface, C_CAM[slot - 1], center, 11)
        label = font.render(str(slot), True, C_HUD)
        surface.blit(label, label.get_rect(center=center))


def camera_button(slot: int) -> pygame.Rect:
    return pygame.Rect(WIDTH - 12 - 42 * (MAX_CAMERAS + 1 - slot), 12, 36, 30)


POSE_FIELDS = ("X (mm)", "Y (mm)", "Z (mm)", "航向 (°)", "俯仰 (°)")
POSE_APPLY = pygame.Rect(455, 177, 63, 30)
NUMBER_TRANSLATION = str.maketrans("０１２３４５６７８９＋－．−", "0123456789+-.-")


def pose_field_rect(index: int) -> pygame.Rect:
    return pygame.Rect(14 + 88 * index, 177, 81, 30)


def camera_pose(cam: Camera) -> tuple[float, ...]:
    return cam.x, cam.y, cam.z, cam.yaw_deg, cam.pitch_deg


@dataclass
class PoseEdit:
    values: list[str]
    field: int = 0
    cursor: int = 0
    select_all: bool = True
    error: str = ""

    def focus(self, index: int):
        self.field = index
        self.cursor = len(self.values[index])
        self.select_all = True

    def insert(self, text: str):
        text = text.translate(NUMBER_TRANSLATION)
        if not text or any(char not in "0123456789.+-eE" for char in text):
            return
        current = self.values[self.field]
        start, end = (0, len(current)) if self.select_all else (self.cursor, self.cursor)
        updated = current[:start] + text + current[end:]
        if len(updated) <= 32:
            self.values[self.field] = updated
            self.cursor = start + len(text)
            self.select_all = False
            self.error = ""

    def handle_key(self, key: int, mod: int):
        current = self.values[self.field]
        if key == pygame.K_TAB:
            step = -1 if mod & pygame.KMOD_SHIFT else 1
            self.focus((self.field + step) % len(self.values))
        elif key == pygame.K_a and mod & (pygame.KMOD_CTRL | pygame.KMOD_META):
            self.select_all = True
        elif key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_HOME, pygame.K_END):
            if key == pygame.K_HOME or (key == pygame.K_LEFT and self.select_all):
                self.cursor = 0
            elif key == pygame.K_END or (key == pygame.K_RIGHT and self.select_all):
                self.cursor = len(current)
            elif key == pygame.K_LEFT:
                self.cursor = max(0, self.cursor - 1)
            else:
                self.cursor = min(len(current), self.cursor + 1)
            self.select_all = False
        elif key in (pygame.K_BACKSPACE, pygame.K_DELETE):
            start, end = (0, len(current)) if self.select_all else (self.cursor, self.cursor)
            if not self.select_all and key == pygame.K_BACKSPACE:
                start = max(0, start - 1)
            elif not self.select_all:
                end = min(len(current), end + 1)
            self.values[self.field] = current[:start] + current[end:]
            self.cursor = start
            self.select_all = False
            self.error = ""


def draw_pose_editor(surface, font, cam: Camera, edit: PoseEdit | None):
    pygame.draw.rect(surface, C_HUD, (8, 150, 516, 64), border_radius=5)
    values = edit.values if edit is not None else [f"{v:.7g}" for v in camera_pose(cam)]
    for index, (label, value) in enumerate(zip(POSE_FIELDS, values)):
        rect = pose_field_rect(index)
        focused = edit is not None and edit.field == index
        if edit is not None and not focused:
            try:
                value = f"{float(value):.7g}"
            except ValueError:
                pass
        surface.blit(font.render(label, True, C_DIM), (rect.x, 151))
        fill = (42, 67, 99) if focused and edit.select_all else C_BG
        pygame.draw.rect(surface, fill, rect, border_radius=4)
        pygame.draw.rect(surface, C_CAM[0] if focused else (72, 87, 111), rect, 1, border_radius=4)
        inner = rect.inflate(-10, -4)
        text = font.render(value, True, C_TEXT)
        caret = font.size(value[:edit.cursor])[0] if focused else 0
        offset = -max(0, caret - inner.width + 1) if focused and not edit.select_all else 0
        previous_clip = surface.get_clip()
        surface.set_clip(inner.clip(previous_clip))
        surface.blit(text, (inner.x + offset, rect.centery - text.get_height() // 2))
        if focused and not edit.select_all:
            x = inner.x + caret + offset
            pygame.draw.line(surface, C_TEXT, (x, inner.y + 4), (x, inner.bottom - 5))
        surface.set_clip(previous_clip)

    button_color = C_CAM[0] if edit is not None else (52, 64, 82)
    pygame.draw.rect(surface, button_color, POSE_APPLY, border_radius=4)
    apply = font.render("应用", True, C_HUD if edit is not None else C_TEXT)
    surface.blit(apply, apply.get_rect(center=POSE_APPLY.center))


def draw_hud(surface, font, field: Field, cameras: dict[int, Camera], selected: int | None,
             visible_count: int, block_count: int, pose_edit: PoseEdit | None = None):
    lines = [
        ("左键选中 / 拖相机    WASD 平移    左 Shift 降低    Tab 升高    方向键转动", C_DIM),
        ("点空白取消选择    + 添加    - 删除    右键拖动 / 滚轮调整观察视角    1/2/3 距离档    C 坐标轴    R 复位", C_DIM),
        (f"相机 {len(cameras)}/{MAX_CAMERAS}    可见方块 {visible_count}/{block_count}    入镜表面为绿色", C_VISIBLE),
    ]
    details = []
    if selected is None:
        lines.append(("未选中相机", C_TEXT))
    else:
        cam = cameras[selected]
        name, dist, tower = field.closest_tower(cam.position[:2])
        info = tower_visibility(cam, tower, field)
        platform = field.platform_at(cam.x, cam.y)
        platform_label = "地面" if platform is field.ground else f"{platform.name} 台面"
        platform_z = platform.top_at(cam.x, cam.y)
        relative_height = cam.z - platform_z
        lines.append((f"相机 #{selected}    点击数值编辑    Enter 应用    Esc 取消", C_TEXT))
        if pose_edit is not None and pose_edit.error:
            details.append((pose_edit.error, C_BAD))
        details.extend([
            (f"相对{platform_label}高度 {relative_height:.0f} mm（基准 Z={platform_z:.0f} mm）", C_TEXT),
            (f"+X 正北  /  +Y 正西  /  +Z 朝上    视场 {cam.fov_v_deg:.1f}°(V) × {cam.fov_h_deg:.1f}°(H)", C_DIM),
            (f"最近塔 {name}    水平距离 {dist / 1000.0:.2f} m", C_TEXT),
        ])
        coverages = [("本机", info)]
        if len(cameras) > 1:
            coverages.append(("多机并集", tower_union_visibility(list(cameras.values()), tower, field)))
        for scope, coverage in coverages:
            by_layer = "  ".join(f"{name} {value * 100:.0f}%" for name, value in coverage["by_layer"].items())
            fraction = coverage["fraction"]
            details.append((f"{scope}采样覆盖率 {fraction * 100:.1f}%    {by_layer}",
                            C_OK if fraction > 0.95 else C_BAD))

    for start_y, group in ((12, lines), (219, details)):
        for row, (text, color) in enumerate(group):
            y = start_y + row * 34
            surf = font.render(text, True, color)
            pygame.draw.rect(surface, C_HUD,
                             (8, y - 3, surf.get_width() + 12, surf.get_height() + 8))
            surface.blit(surf, (14, y))
    if selected is not None:
        draw_pose_editor(surface, font, cam, pose_edit)


def draw_camera_preview(surface, font, cameras, selected, frame, status):
    panel = pygame.Rect(SCENE_WIDTH, 0, WIDTH - SCENE_WIDTH, HEIGHT)
    pygame.draw.rect(surface, C_HUD, panel)
    pygame.draw.line(surface, (55, 67, 86), panel.topleft, panel.bottomleft)
    surface.blit(font.render("相机画面", True, C_TEXT), (PREVIEW_RECT.x, 15))
    for slot in cameras:
        rect = camera_button(slot)
        color = C_CAM[slot - 1]
        pygame.draw.rect(surface, color if slot == selected else C_HUD, rect, border_radius=4)
        pygame.draw.rect(surface, color, rect, 1, border_radius=4)
        label = font.render(f"#{slot}", True, C_HUD if slot == selected else color)
        surface.blit(label, label.get_rect(center=rect.center))

    pygame.draw.rect(surface, C_BG, PREVIEW_RECT)
    if frame is None:
        empty = font.render("选中一台相机后显示实时画面", True, C_DIM)
        surface.blit(empty, empty.get_rect(center=PREVIEW_RECT.center))
    else:
        surface.blit(frame, frame.get_rect(center=PREVIEW_RECT.center))
    pygame.draw.rect(surface, (62, 75, 94), PREVIEW_RECT.inflate(2, 2), 1)

    y = PREVIEW_RECT.bottom + 14
    if selected is not None:
        width, height = cameras[selected].image_size
        info = f"相机 #{selected}    {width} × {height}    P 保存 PNG"
        surface.blit(font.render(info, True, C_TEXT), (PREVIEW_RECT.x, y))
        y += 29
    if status:
        message, success = status
        for line in message.splitlines():
            surface.blit(font.render(line, True, C_OK if success else C_BAD), (PREVIEW_RECT.x, y))
            y += 25


TOWER_PANEL_TOP = 418
TOWER_ROW_HEIGHT = 40
TOWER_ALL_FULL = pygame.Rect(PREVIEW_RECT.right - 196, TOWER_PANEL_TOP - 4, 96, 28)
TOWER_ALL_EMPTY = pygame.Rect(PREVIEW_RECT.right - 92, TOWER_PANEL_TOP - 4, 92, 28)
TOWER_PARTS = ("塔基", "中段", "塔顶")


def tower_button(site_id: int, part: int) -> pygame.Rect:
    """塔状态面板中某个建塔处第 part 层（0 塔基、1 中段、2 塔顶）的按钮。"""
    x = PREVIEW_RECT.x + 112 + (0, 84, 168)[part]
    y = TOWER_PANEL_TOP + 34 + TOWER_ROW_HEIGHT * site_id
    return pygame.Rect(x, y, (76, 76, 128)[part], 30)


def cycle_tower(state: TowerState, part: int) -> TowerState:
    """点击按钮时的下一个状态：方块 无→红→蓝→无，塔顶 无→红面→蓝面→侧面→无。
    中段只能放在塔基上，去掉塔基时一并去掉中段。"""
    blocks = list(state.blocks)
    if part == 2:
        options = (None, *TOP_STATES)
        return TowerState(state.blocks, options[(options.index(state.top) + 1) % len(options)])
    if part == 1 and not blocks:
        return state
    current = blocks[part] if part < len(blocks) else None
    following = {None: RED, RED: BLUE, BLUE: None}[current]
    blocks = blocks[:part] + ([following] if following is not None else [])
    if following is not None and part == 0 and len(state.blocks) == 2:
        blocks.append(state.blocks[1])
    return TowerState(tuple(blocks), state.top)


def draw_tower_panel(surface, font, field: Field):
    surface.blit(font.render("塔状态（点击切换）", True, C_TEXT), (PREVIEW_RECT.x, TOWER_PANEL_TOP))
    for rect, label in ((TOWER_ALL_FULL, "全部满塔"), (TOWER_ALL_EMPTY, "全部清空")):
        pygame.draw.rect(surface, (52, 64, 82), rect, border_radius=4)
        text = font.render(label, True, C_TEXT)
        surface.blit(text, text.get_rect(center=rect.center))
    for site in SITES:
        state = field.tower_states[site.id]
        y = tower_button(site.id, 0).centery
        name = f"#{site.id}  {'L2' if site.level == 2 else 'L1'}"
        label = font.render(name, True, C_DIM)
        surface.blit(label, (PREVIEW_RECT.x, y - label.get_height() // 2))
        for part in range(3):
            rect = tower_button(site.id, part)
            if part < 2:
                team = state.blocks[part] if part < len(state.blocks) else None
                enabled = part == 0 or bool(state.blocks)
                text = TOWER_PARTS[part] + (" —" if team is None else (" 红" if team == RED else " 蓝"))
                fill = TEAM_BLOCK_COLORS[team] if team is not None else C_BG
            else:
                enabled, text = True, TOP_LABELS[state.top] if state.top else "塔顶 —"
                fill = C_BG
            pygame.draw.rect(surface, fill, rect, border_radius=4)
            if part == 2 and state.top is not None:
                red, blue = TEAM_BLOCK_COLORS[RED], TEAM_BLOCK_COLORS[BLUE]
                if state.top == "side":
                    left, right = rect.copy(), rect.copy()
                    left.width //= 2
                    right.x, right.width = left.right, rect.width - left.width
                    pygame.draw.rect(surface, red, left, border_top_left_radius=4, border_bottom_left_radius=4)
                    pygame.draw.rect(surface, blue, right, border_top_right_radius=4, border_bottom_right_radius=4)
                else:
                    pygame.draw.rect(surface, red if state.top == "red" else blue, rect, border_radius=4)
            pygame.draw.rect(surface, (72, 87, 111), rect, 1, border_radius=4)
            caption = font.render(text, True, C_TEXT if enabled else (80, 90, 105))
            surface.blit(caption, caption.get_rect(center=rect.center))


# --------------------------------------------------------------------------- #
# 交互
# --------------------------------------------------------------------------- #
def point_in_poly(pt, poly) -> bool:
    """射线法判点在多边形内（屏幕坐标）。"""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + 1e-12)
            if x < xin:
                inside = not inside
    return inside


def pick_camera(view: ViewCam, cameras: dict[int, Camera], mouse) -> int | None:
    """编号标记优先，标记重叠时优先选择距鼠标最近的相机。"""
    markers = []
    frustums = []
    for slot, cam in cameras.items():
        apex, depth = view.project(cam.position)
        distance = math.hypot(*(apex[0] - mouse))
        if depth[0] > 50 and distance <= 16:
            markers.append((distance, depth[0], slot))
        else:
            for face in frustum_polys(cam):
                points, depths = view.project(face)
                if np.all(depths > 50) and point_in_poly(mouse, points):
                    frustums.append((depths.mean(), slot))
    if markers:
        return min(markers)[-1]
    return min(frustums)[-1] if frustums else None


def drag_to_ground(view: ViewCam, mouse, z_plane: float):
    """把屏幕鼠标点投到 ``z = z_plane`` 的水平面上，返回世界 (x, y)。"""
    origin = view.position
    direction = view.ray(*mouse)
    if abs(direction[2]) < 1e-6:
        return None
    t = (z_plane - origin[2]) / direction[2]
    if t <= 0:
        return None
    return origin + direction * t


def move_camera(field: Field, cam: Camera, x: float, y: float, z: float):
    """设置光心坐标，Z 不低于目标 X/Y 所在位置的台面。"""
    cam.x, cam.y = x, y
    cam.height = max(z, field.platform_at(x, y).top_at(x, y)) - cam.ground_z


def place_camera(field: Field, cam: Camera, tower: Box, distance: float, angle: float = 45.0):
    cx = (tower.x0 + tower.x1) / 2.0
    cy = (tower.y0 + tower.y1) / 2.0
    radians = math.radians(angle)
    x = cx + distance * math.cos(radians)
    y = cy + distance * math.sin(radians)
    move_camera(field, cam, x, y, cam.z)
    cam.yaw_deg = angle - 180.0


def default_camera(field: Field, slot: int, distance: float = 800.0) -> Camera:
    """保留原先上下相机的位姿，第三、四台放在两侧并朝向同一座塔。"""
    height, pitch, angle = ((500.0, 0.0, 45.0), (600.0, 29.7, 45.0),
                            (500.0, 0.0, 25.0), (600.0, 29.7, 65.0))[slot - 1]
    cam = Camera(height=height, pitch_deg=pitch)
    place_camera(field, cam, field.reference_tower(), distance, angle)
    return cam


# 每次按键及其长按重复的步长，单位 mm 或度。
POSE_KEYS = {
    pygame.K_w: ("y", 25.0), pygame.K_s: ("y", -25.0),
    pygame.K_a: ("x", -25.0), pygame.K_d: ("x", 25.0),
    pygame.K_LSHIFT: ("height", -10.0), pygame.K_TAB: ("height", 10.0),
    pygame.K_LEFT: ("yaw_deg", 2.0), pygame.K_RIGHT: ("yaw_deg", -2.0),
    pygame.K_UP: ("pitch_deg", 1.0), pygame.K_DOWN: ("pitch_deg", -1.0),
}
DISTANCE_KEYS = {pygame.K_1: 500.0, pygame.K_2: 1000.0, pygame.K_3: 2000.0}


class Simulation:
    def __init__(self, field: Field, initial_count: int, view_settings: tuple[float, ...] | None,
                 capture_dir: Path = CAPTURE_DIR):
        self.field = field
        self.initial_count = initial_count
        self.view_settings = view_settings
        self.rebuild_scene()
        self.capture_dir = capture_dir
        self.capture_status: tuple[str, bool] | None = None
        self.preview_key = None
        self.preview_frame = None
        self.coverage: dict[int, tuple[tuple[float, ...], VisibleSurfaces]] = {}
        self.held_keys: dict[int, int] = {}
        self.pose_edit: PoseEdit | None = None
        self.show_axes = False
        self.running = True
        self.reset()

    def rebuild_scene(self):
        """塔的状态变化后重建方块和相机画面用的表面，并让缓存失效。"""
        self.blocks = self.field.blocks()
        self.camera_faces = tuple(camera_scene_faces(self.field, self.blocks))
        self.coverage = {}
        self.preview_key = None
        self.dirty = True

    def set_tower(self, site_id: int, state: TowerState):
        self.field.set_tower(site_id, state)
        self.rebuild_scene()

    def click_tower_panel(self, pos) -> bool:
        """处理塔状态面板的点击，点中按钮时返回 True。"""
        if TOWER_ALL_FULL.collidepoint(pos) or TOWER_ALL_EMPTY.collidepoint(pos):
            full = TOWER_ALL_FULL.collidepoint(pos)
            for site in SITES:
                self.field.set_tower(site.id, default_tower_state(site) if full else TowerState())
            self.rebuild_scene()
            return True
        for site in SITES:
            for part in range(3):
                if tower_button(site.id, part).collidepoint(pos):
                    state = self.field.tower_states[site.id]
                    self.set_tower(site.id, cycle_tower(state, part))
                    return True
        return False

    def reset(self):
        self.cameras = {slot: default_camera(self.field, slot)
                        for slot in range(1, self.initial_count + 1)}
        self.view = ViewCam(np.array([0.0, 0.0, L1_TOP_Z]))
        if self.view_settings is not None:
            self.view.distance, self.view.azimuth_deg, self.view.elevation_deg = self.view_settings
        self.orbiting = False
        self.select(1)

    def select(self, slot: int | None):
        self.stop_pose_edit()
        self.selected = slot
        self.held_keys.clear()
        self.drag_offset = None
        self.dirty = True

    def focus_pose_field(self, index: int):
        if self.pose_edit is None:
            self.pose_edit = PoseEdit([str(value) for value in camera_pose(self.cameras[self.selected])])
            self.held_keys.clear()
            self.drag_offset = None
            if pygame.display.get_init():
                pygame.key.start_text_input()
        self.pose_edit.focus(index)
        if pygame.display.get_init():
            pygame.key.set_text_input_rect(pose_field_rect(index))
        self.dirty = True

    def stop_pose_edit(self):
        if self.pose_edit is not None:
            self.pose_edit = None
            if pygame.display.get_init():
                pygame.key.stop_text_input()
            self.dirty = True

    def apply_pose_edit(self):
        edit = self.pose_edit
        if edit is None:
            return
        pose = []
        for index, text in enumerate(edit.values):
            try:
                value = float(text)
            except ValueError:
                value = math.nan
            if not math.isfinite(value):
                edit.error = f"{POSE_FIELDS[index]} 请输入有效数值"
            elif index == 3 and not -180 <= value <= 180:
                edit.error = "航向请输入 −180° 到 +180°"
            elif index == 4 and not -89 <= value <= 89:
                edit.error = "俯仰请输入 −89° 到 +89°"
            else:
                pose.append(value)
                continue
            self.focus_pose_field(index)
            return

        cam = self.cameras[self.selected]
        x, y, z, yaw, pitch = pose
        move_camera(self.field, cam, x, y, z)
        cam.yaw_deg, cam.pitch_deg = yaw, pitch
        self.stop_pose_edit()

    def change_pose(self, key: int, steps: int = 1):
        cam = self.cameras[self.selected]
        attribute, step = POSE_KEYS[key]
        old = getattr(cam, attribute)
        value = old + steps * step
        if attribute == "pitch_deg":
            value = max(-89.0, min(89.0, value))
        elif attribute == "yaw_deg":
            value = (value + 180.0) % 360.0 - 180.0
        if attribute in ("x", "y", "height"):
            old_z = cam.z
            x = value if attribute == "x" else cam.x
            y = value if attribute == "y" else cam.y
            z = value + cam.ground_z if attribute == "height" else old_z
            move_camera(self.field, cam, x, y, z)
            if cam.z != old_z:
                self.drag_offset = None
        else:
            setattr(cam, attribute, value)
        if getattr(cam, attribute) != old:
            self.dirty = True

    def repeat_pose_keys(self, now: int):
        for key, deadline in self.held_keys.items():
            if now >= deadline:
                steps = 1 + (now - deadline) // POSE_REPEAT_INTERVAL_MS
                self.change_pose(key, steps)
                self.held_keys[key] = deadline + steps * POSE_REPEAT_INTERVAL_MS

    def handle_event(self, event, now: int):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.WINDOWEXPOSED:
            self.dirty = True
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.held_keys.clear()
            self.drag_offset = None
            self.orbiting = False
        elif event.type == pygame.TEXTINPUT and self.pose_edit is not None:
            self.pose_edit.insert(event.text)
            self.dirty = True
        elif event.type == pygame.KEYUP:
            self.held_keys.pop(event.key, None)
        elif event.type == pygame.KEYDOWN:
            self.key_down(event, now)
        elif event.type == pygame.MOUSEWHEEL and event.y:
            factor = 0.9 ** event.y if event.y > 0 else 1.1 ** -event.y
            self.view.distance = float(np.clip(self.view.distance * factor, 800.0, 30000.0))
            self.dirty = True
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                self.orbiting = False
                if self.selected is not None:
                    for index in range(len(POSE_FIELDS)):
                        if pose_field_rect(index).collidepoint(event.pos):
                            self.focus_pose_field(index)
                            return
                    if POSE_APPLY.collidepoint(event.pos):
                        self.apply_pose_edit()
                        return
                for slot in self.cameras:
                    if camera_button(slot).collidepoint(event.pos):
                        self.select(slot)
                        return
                if self.click_tower_panel(event.pos):
                    return
                if event.pos[0] >= SCENE_WIDTH:
                    return
                self.select(pick_camera(self.view, self.cameras, event.pos))
                if self.selected is not None:
                    cam = self.cameras[self.selected]
                    anchor = drag_to_ground(self.view, event.pos, cam.z)
                    if anchor is not None:
                        self.drag_offset = cam.position[:2] - anchor[:2]
            elif event.button == 3 and event.pos[0] < SCENE_WIDTH:
                self.drag_offset = None
                self.orbiting = True
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.drag_offset = None
            elif event.button == 3:
                self.orbiting = False
        elif event.type == pygame.MOUSEMOTION:
            if self.orbiting:
                dx, dy = event.rel
                self.view.azimuth_deg -= dx * 0.35
                self.view.elevation_deg = float(np.clip(self.view.elevation_deg + dy * 0.25, 4.0, 88.0))
                self.dirty = True
            elif self.drag_offset is not None:
                cam = self.cameras[self.selected]
                target = drag_to_ground(self.view, event.pos, cam.z)
                if target is not None:
                    x, y = map(float, target[:2] + self.drag_offset)
                    old_z = cam.z
                    move_camera(self.field, cam, x, y, old_z)
                    if cam.z != old_z:
                        anchor = drag_to_ground(self.view, event.pos, cam.z)
                        self.drag_offset = cam.position[:2] - anchor[:2] if anchor is not None else None
                    self.dirty = True

    def key_down(self, event, now: int):
        key = event.key
        mod = getattr(event, "mod", 0)
        if key in (pygame.K_c, pygame.K_p) and not mod & (pygame.KMOD_CTRL | pygame.KMOD_META | pygame.KMOD_ALT):
            if key == pygame.K_c:
                self.show_axes = not self.show_axes
                self.dirty = True
            else:
                self.save_capture()
            return
        if self.pose_edit is not None:
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.apply_pose_edit()
            elif key == pygame.K_ESCAPE:
                self.stop_pose_edit()
            else:
                self.pose_edit.handle_key(key, mod)
                self.dirty = True
            return

        shift = mod & pygame.KMOD_SHIFT
        plus = (key in (pygame.K_PLUS, pygame.K_KP_PLUS) or (key == pygame.K_EQUALS and shift)
                or getattr(event, "unicode", "") == "+")
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_r:
            self.reset()
        elif self.selected is None:
            if plus and len(self.cameras) < MAX_CAMERAS:
                slot = next(slot for slot in range(1, MAX_CAMERAS + 1) if slot not in self.cameras)
                self.cameras[slot] = default_camera(self.field, slot)
                self.dirty = True
        elif key == pygame.K_KP_MINUS or (key == pygame.K_MINUS and not shift):
            del self.cameras[self.selected]
            self.select(None)
        elif key in POSE_KEYS and key not in self.held_keys:
            self.change_pose(key)
            self.held_keys[key] = now + POSE_REPEAT_DELAY_MS
        elif key in DISTANCE_KEYS:
            cam = self.cameras[self.selected]
            _, _, tower = self.field.closest_tower(cam.position[:2])
            place_camera(self.field, cam, tower, DISTANCE_KEYS[key])
            self.drag_offset = None
            self.dirty = True

    def visible_union(self) -> VisibleSurfaces:
        coverage = {}
        visible: VisibleSurfaces = {}
        for slot, cam in self.cameras.items():
            pose = cam.x, cam.y, cam.z, cam.yaw_deg, cam.pitch_deg, cam.fov_v_deg, cam.aspect, cam.near, cam.far
            cached = self.coverage.get(slot)
            if cached is None or cached[0] != pose:
                cached = (pose, visible_block_surfaces(cam, self.blocks, self.field.occluders))
            coverage[slot] = cached
            for face, patches in cached[1].items():
                visible.setdefault(face, []).extend(patches)
        self.coverage = coverage
        return visible

    def selected_preview(self):
        if self.selected is None:
            return None
        cam = self.cameras[self.selected]
        key = (camera_pose(cam), cam.fov_v_deg, cam.aspect, cam.near, cam.far)
        if self.preview_key != key:
            height = min(PREVIEW_RECT.height, round(PREVIEW_RECT.width / cam.aspect))
            size = round(height * cam.aspect), height
            self.preview_frame = render_camera_frame(cam, self.camera_faces, size, C_BG)
            self.preview_key = key
        return self.preview_frame

    def save_capture(self):
        self.dirty = True
        if self.selected is None:
            self.capture_status = ("请先选中一台相机", False)
            return
        cam = self.cameras[self.selected]
        frame = render_camera_frame(cam, self.camera_faces, cam.image_size, C_BG)
        prefix = f"camera-{self.selected}_{datetime.now():%Y%m%d-%H%M%S}_"
        path = None
        try:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.capture_dir, prefix=prefix, suffix=".png", delete=False) as output:
                path = Path(output.name)
                pygame.image.save(frame, output, path.name)
        except (OSError, pygame.error) as error:
            if path is not None:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
            self.capture_status = ("保存失败，详见终端", False)
            print(f"保存相机画面失败：{error}", file=sys.stderr)
            return
        self.capture_status = (f"已保存到 {path.parent.name}/\n{path.name}", True)
        print(f"已保存相机画面 {path}")

    def draw(self, surface, font):
        visible = self.visible_union()
        visible_count = len({box for box, _ in visible})
        surface.fill(C_BG)
        scene = surface.subsurface((0, 0, SCENE_WIDTH, HEIGHT))
        draw_scene(scene, self.view, self.field, self.cameras, self.blocks, visible, self.selected, font,
                   self.show_axes)
        draw_hud(scene, font, self.field, self.cameras, self.selected, visible_count, len(self.blocks), self.pose_edit)
        draw_camera_preview(surface, font, self.cameras, self.selected, self.selected_preview(), self.capture_status)
        draw_tower_panel(surface, font, self.field)
        self.dirty = False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ABU2027 相机视场仿真器")
    parser.add_argument("--shot", default=None, help="无头模式：渲染到指定 PNG 后退出")
    parser.add_argument("--cameras", type=int, choices=range(1, MAX_CAMERAS + 1),
                        help="启动相机数量，交互默认 1 台，截图默认 2 台")
    parser.add_argument("--view", help="观察相机：距离,方位角,俯角")
    parser.add_argument("--tilt", help="无头模式：第 2 台相机相对 L1 的高度,俯仰（单机时设置第 1 台）")
    parser.add_argument("--dist", type=float, default=800.0, help="无头模式：相机到塔的水平距离 mm")
    parser.add_argument("--towers", default="",
                        help='塔的状态，如 "all=,3=RB/r,7=R"：R/B 为塔基、中段颜色，/r /b /s 为塔顶红面、蓝面、侧面朝上')
    args = parser.parse_args(argv)
    try:
        tower_states = parse_tower_states(args.towers)
    except ValueError as error:
        parser.error(str(error))

    view_settings = None
    if args.view is not None:
        try:
            distance, azimuth, elevation = map(float, args.view.split(","))
            view_settings = distance, azimuth, elevation
            if distance <= 0 or not all(map(math.isfinite, view_settings)):
                raise ValueError
        except ValueError:
            parser.error("--view 需要正距离、方位角和俯角，用逗号分隔")

    count = args.cameras or (2 if args.shot else 1)
    sim = Simulation(Field(tower_states=tower_states), count, view_settings)
    if args.shot:
        if args.dist <= 0 or not math.isfinite(args.dist):
            parser.error("--dist 需要正的有限距离")
        sim.cameras = {slot: default_camera(sim.field, slot, args.dist) for slot in sim.cameras}
        if args.tilt is not None:
            try:
                height, pitch = map(float, args.tilt.split(","))
                if not math.isfinite(height) or height < 0 or not -89 <= pitch <= 89:
                    raise ValueError
            except ValueError:
                parser.error("--tilt 需要非负高度和 −89 到 89 度的俯仰，用逗号分隔")
            camera = sim.cameras[min(count, 2)]
            move_camera(sim.field, camera, camera.x, camera.y, camera.ground_z + height)
            camera.pitch_deg = pitch
        tower = sim.field.reference_tower()
        center = np.array([(tower.x0 + tower.x1) / 2, (tower.y0 + tower.y1) / 2, tower.z0])
        sim.view = ViewCam(center, *(view_settings or (3200.0, 160.0, 28.0)))

    pygame.font.init()
    font = _load_font(17)
    try:
        if args.shot:
            surface = pygame.Surface((WIDTH, HEIGHT))
            sim.draw(surface, font)
            pygame.image.save(surface, args.shot)
            print(f"已渲染 {args.shot}")
            return 0

        pygame.display.init()
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.key.stop_text_input()
        pygame.display.set_caption("ABU2027 相机视场仿真")
        clock = pygame.time.Clock()
        while sim.running:
            now = pygame.time.get_ticks()
            for event in pygame.event.get():
                sim.handle_event(event, now)
            sim.repeat_pose_keys(now)
            if sim.dirty:
                sim.draw(screen, font)
                pygame.display.flip()
            clock.tick(FPS)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
