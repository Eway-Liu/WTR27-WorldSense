"""场地几何（规则 V3 附录 3）。

坐标系与 simulation 一致：单位 mm，原点在场地中心地面，+X 正北、+Y 正西、+Z 向上。
红方在西半场（Y > 0），蓝方在东半场（Y < 0）。
"""
import math
from dataclasses import dataclass
from typing import Optional

from .field_layout import BUILD_SITE_HALF_MM, TOWER_SITE_CENTERS_MM

RED, BLUE = 0, 1

FIELD_HALF = 5500.0  # 场地 11000 x 11000（围栏内侧）
L1_HALF = 3000.0     # L1 为 6000 x 6000（含围栏）
L2_HALF = 1500.0     # L2 为 3000 x 3000
L1_HEIGHT = 600.0    # L1 高出地面
L2_HEIGHT = 300.0    # L2 高出 L1
FENCE = 50.0
SITE = 2 * BUILD_SITE_HALF_MM  # 建塔处边长
PEDESTAL_R = 135.0   # 中央基座半径
PEDESTAL_HEIGHT = 800.0


def team_side(team):
    """本队半场的 Y 符号：红方 +1（西），蓝方 −1（东）。"""
    return 1 if team == RED else -1


@dataclass(frozen=True)
class Site:
    id: int
    x: float
    y: float
    level: int             # 1 = L1, 2 = L2
    owner: Optional[int]   # None 为公共建塔处


def _site(site_id, x, y):
    if max(abs(x), abs(y)) <= L2_HALF:
        return Site(site_id, x, y, 2, None)
    return Site(site_id, x, y, 1, None if abs(y) < 1e-9 else RED if y > 0 else BLUE)


SITES = tuple(_site(i, float(x), float(y)) for i, x, y in sorted(TOWER_SITE_CENTERS_MM))
assert [s.id for s in SITES] == list(range(len(SITES)))

PEDESTAL = (0.0, 0.0)
# 传递区靠 L1 一侧的边缘中点，BR 在 L1 上伸入传递区拿取
TRANSFER = ((-1300.0, L1_HALF), (-1300.0, -L1_HALF))
START = ((-1300.0, 2500.0), (-1300.0, -2500.0))


def legal(team, level, x, y, r):
    """半径 r 的 BR 中心能否位于 (x, y)。BR 在 L1 上只能待在本方半场，L2 全公共。"""
    r -= 1e-6
    if level == 1:
        lim = L1_HALF - FENCE - r
        own = y * team_side(team)
        if not (r <= own <= lim and abs(x) <= lim):
            return False
        if max(abs(x), abs(y)) < L2_HALF + r:
            return False
    else:
        if max(abs(x), abs(y)) > L2_HALF - r:
            return False
        if math.hypot(x, y) < PEDESTAL_R + r:
            return False
    return all(s.level != level or math.hypot(x - s.x, y - s.y) >= SITE / 2 + r
               for s in SITES)
