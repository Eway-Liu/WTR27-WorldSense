"""场地几何（规则 V3 附录 3）。单位：米；原点在场地中心，x 向东（蓝方为正），y 向北。"""
import math
from dataclasses import dataclass
from typing import Optional

RED, BLUE = 0, 1

L1_HALF = 3.0       # L1 为 6 m x 6 m（含围栏）
L2_HALF = 1.5       # L2 为 3 m x 3 m
L2_HEIGHT = 0.30    # L2 高出 L1 300 mm
FENCE = 0.05
SITE = 0.5          # 建塔处边长
PEDESTAL_R = 0.135  # 中央基座半径


@dataclass(frozen=True)
class Site:
    id: int
    x: float
    y: float
    level: int             # 1 = L1, 2 = L2
    owner: Optional[int]   # None 为公共建塔处


_c = L1_HALF - FENCE - SITE / 2
_d = L2_HALF - SITE / 2
SITES = (
    Site(0, -_c, _c, 1, RED), Site(1, -_c, -_c, 1, RED),
    Site(2, _c, _c, 1, BLUE), Site(3, _c, -_c, 1, BLUE),
    Site(4, 0.0, _c, 1, None), Site(5, 0.0, -_c, 1, None),
    Site(6, -_d, _d, 2, None), Site(7, -_d, -_d, 2, None),
    Site(8, _d, _d, 2, None), Site(9, _d, -_d, 2, None),
)

PEDESTAL = (0.0, 0.0)
PEDESTAL_HEIGHT = 0.8
# 传递区靠 L1 一侧的边缘中点，BR 在 L1 上伸入传递区拿取
TRANSFER = ((-L1_HALF, -1.3), (L1_HALF, -1.3))
START = ((-2.5, -1.3), (2.5, -1.3))


def legal(team, level, x, y, r):
    """半径 r 的 BR 中心能否位于 (x, y)。BR 在 L1 上只能待在本方半场，L2 全公共。"""
    r -= 1e-9
    if level == 1:
        lim = L1_HALF - FENCE - r
        sx = x if team == BLUE else -x
        if not (r <= sx <= lim and abs(y) <= lim):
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
