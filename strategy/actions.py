"""高层动作（宏动作）编号：策略层与仿真层共用的动作空间定义。"""
from typing import NamedTuple

from common.field import BLUE, SITES

N_SITES = len(SITES)
WAIT, PICK_BLOCK, PICK_TOP = 0, 1, 2
PLACE_BLOCK, PLACE_TOP, FLIP_TOP = 3, 3 + N_SITES, 3 + 2 * N_SITES
PICK_STONE, PLACE_STONE = 3 + 3 * N_SITES, 4 + 3 * N_SITES
DISCARD_BLOCK, RETURN_BLOCK, RETURN_TOP = 5 + 3 * N_SITES, 6 + 3 * N_SITES, 7 + 3 * N_SITES
N_MACROS = 8 + 3 * N_SITES

# 云台注视目标：GAZE_SITE + i 为建塔处 i
GAZE_AUTO, GAZE_SITE = 0, 1
GAZE_PEDESTAL = GAZE_SITE + N_SITES
GAZE_OWN_TRANSFER, GAZE_OPP_TRANSFER, GAZE_OPPONENT, GAZE_SELF, GAZE_SCAN = (GAZE_PEDESTAL + k for k in range(1, 6))
N_GAZES = GAZE_SCAN + 1
MACRO_TIMEOUT = 20.0


def macro_name(m):
    names = {WAIT: "WAIT", PICK_BLOCK: "PICK_BLOCK", PICK_TOP: "PICK_TOP", PICK_STONE: "PICK_STONE",
             PLACE_STONE: "PLACE_STONE", DISCARD_BLOCK: "DISCARD_BLOCK", RETURN_BLOCK: "RETURN_BLOCK",
             RETURN_TOP: "RETURN_TOP"}
    if m in names:
        return names[m]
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


def gaze_name(g):
    if GAZE_SITE <= g < GAZE_PEDESTAL:
        return f"SITE({g - GAZE_SITE})"
    return {GAZE_AUTO: "AUTO", GAZE_PEDESTAL: "PEDESTAL", GAZE_OWN_TRANSFER: "OWN_TRANSFER",
            GAZE_OPP_TRANSFER: "OPP_TRANSFER", GAZE_OPPONENT: "OPPONENT", GAZE_SELF: "SELF",
            GAZE_SCAN: "SCAN"}[g]


def gaze_to_real(team, g):
    """网络视角下的注视目标 -> 真实编号，只有建塔处目标按东西镜像变换。"""
    if team != BLUE or not GAZE_SITE <= g < GAZE_PEDESTAL:
        return g
    return GAZE_SITE + MIRROR[g - GAZE_SITE]


class Decision(NamedTuple):
    """一次决策：高层动作 + 云台注视目标。"""
    macro: int
    gaze: int = GAZE_AUTO
