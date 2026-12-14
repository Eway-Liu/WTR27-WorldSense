"""动作可行概率、掩码与前提失效判定：只依赖 WorldState（设计文档 5.3 前提表）。"""
import numpy as np

from common.field import SITES
from .actions import (DISCARD_BLOCK, N_MACROS, N_SITES, PICK_BLOCK, PICK_STONE, PICK_TOP,
                      PLACE_BLOCK, PLACE_STONE, RETURN_BLOCK, RETURN_TOP, WAIT)

THETA_SELECT = 0.1   # 可行概率不低于此值才允许选择
THETA_ABORT = 0.05   # 可行概率低于此值视为前提失效，中止当前动作


def _free_slot(h):
    """手里有空余携带位的概率。"""
    return (1.0 - h.stone) * (h.blocks[0] + h.blocks[1] * (1.0 - h.top))


def _site_allowed(ws, i):
    """对方专属建塔处不能做任何建塔处动作（放块、放塔顶、翻转）。"""
    owner = SITES[i].owner
    return owner is None or owner == ws.team


def feasibility(ws, m, cfg):
    h, s = ws.me.holding, ws.supply
    if m == WAIT:
        return 1.0
    if m == PICK_BLOCK:
        return float(s.blocks >= 1) * _free_slot(h)
    if m == PICK_TOP:
        return float(s.tops >= 1) * _free_slot(h) * (1.0 - h.top)
    if m == PICK_STONE:
        return s.stone_ready * (1.0 - h.stone) * h.blocks[0] * (1.0 - h.top)
    if m == PLACE_STONE:
        return h.stone * float(ws.pedestal[0])
    if m == DISCARD_BLOCK:
        return 1.0 - h.blocks[0]
    not_full = float(s.blocks + s.tops < cfg.transfer_capacity)
    if m == RETURN_BLOCK:
        return (1.0 - h.blocks[0]) * not_full
    if m == RETURN_TOP:
        return h.top * not_full
    kind, i = divmod(m - PLACE_BLOCK, N_SITES)
    t = ws.towers[i]
    if kind == 0:
        return (1.0 - h.blocks[0]) * t.p_open() * _site_allowed(ws, i)
    if kind == 1:
        return h.top * t.p_ready_for_top() * _site_allowed(ws, i)
    return t.p_top(1 - ws.team) * _free_slot(h) * _site_allowed(ws, i)


def mask(ws, cfg):
    """可选动作；正在运行的动作只要可行概率不低于中止阈值就保持可选（两阈值滞回，设计 5.3）。"""
    prob = ws.tactics.feasible if ws.tactics is not None else np.array(
        [feasibility(ws, m, cfg) for m in range(N_MACROS)])
    out = prob >= THETA_SELECT
    cur = ws.me.current
    if cur is not None and cur.status == "running":
        out[cur.macro] = prob[cur.macro] >= THETA_ABORT
    return out


def premise_failed(ws, m, cfg):
    return feasibility(ws, m, cfg) < THETA_ABORT
