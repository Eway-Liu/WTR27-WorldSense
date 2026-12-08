"""高层动作（宏动作）编号：策略层与仿真层共用的动作空间定义。"""
from common.field import BLUE, SITES

N_SITES = len(SITES)
WAIT, PICK_BLOCK, PICK_TOP = 0, 1, 2
PLACE_BLOCK, PLACE_TOP, FLIP_TOP = 3, 3 + N_SITES, 3 + 2 * N_SITES
PICK_STONE, PLACE_STONE = 3 + 3 * N_SITES, 4 + 3 * N_SITES
N_MACROS = 5 + 3 * N_SITES
MACRO_TIMEOUT = 20.0


def macro_name(m):
    if m in (WAIT, PICK_BLOCK, PICK_TOP, PICK_STONE, PLACE_STONE):
        return {WAIT: "WAIT", PICK_BLOCK: "PICK_BLOCK", PICK_TOP: "PICK_TOP",
                PICK_STONE: "PICK_STONE", PLACE_STONE: "PLACE_STONE"}[m]
    kind, i = divmod(m - PLACE_BLOCK, N_SITES)
    return f"{('PLACE_BLOCK', 'PLACE_TOP', 'FLIP_TOP')[kind]}({i})"


# 东西镜像（Y 取反）后的建塔处编号
MIRROR = tuple(next(j.id for j in SITES if (j.x, j.y) == (s.x, -s.y)) for s in SITES)


def to_real(team, m):
    """网络视角下的高层动作编号 -> 真实编号（红方不变）。"""
    if team != BLUE or not PLACE_BLOCK <= m < PLACE_BLOCK + 3 * N_SITES:
        return m
    kind, i = divmod(m - PLACE_BLOCK, N_SITES)
    return PLACE_BLOCK + kind * N_SITES + MIRROR[i]
