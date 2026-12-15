"""抢石开局。塔号按红方视角指定，蓝方镜像。"""
import math

from common.field import SITES, TRANSFER
from strategy.actions import (FLIP_TOP, MIRROR, PICK_BLOCK, PICK_STONE, PICK_TOP, PLACE_BLOCK,
                              PLACE_STONE, PLACE_TOP, RETURN_BLOCK, RETURN_TOP, WAIT)
from .pilot import truth_valid

MODES = ("strict", "opportunistic")
OPENINGS = tuple((route, mode) for route in ((0, 5), (1, 5), (0, 7), (0, 2)) for mode in MODES) + (
    ((2, 0), "opportunistic"),)


def opening_move(sim, team, opening, mode):
    r = sim.robots[team]
    first, second = (MIRROR[i] if team else i for i in opening)

    def valid(m):
        return truth_valid(sim, team, m)

    if valid(PLACE_STONE):
        return PLACE_STONE
    if valid(PICK_STONE):
        return PICK_STONE

    def free_slot():
        if valid(RETURN_BLOCK):
            return RETURN_BLOCK
        if valid(RETURN_TOP):
            return RETURN_TOP
        # 传递区满了，退不回的物品就近用掉。
        for s in sorted(SITES, key=lambda s: math.hypot(r.x - s.x, r.y - s.y)):
            for m in (PLACE_BLOCK + s.id, PLACE_TOP + s.id):
                if valid(m):
                    return m
        return WAIT

    if sim.unlocked[team]:
        # 运输石头期间在传递区附近补地块，优先腾空载物位。
        near = MIRROR[2] if team else 2
        if valid(PLACE_BLOCK + near):
            return PLACE_BLOCK + near
        if r.items:
            return free_slot()
        if (sim.stone_eta[team] is not None and sim.stone_eta[team] - sim.t > 6
                and len(sim.towers[near].blocks) < 2 and valid(PICK_BLOCK)):
            return PICK_BLOCK
        return WAIT

    if mode == "opportunistic" and sim.full_towers(team):
        flips = [s for s in SITES if valid(FLIP_TOP + s.id)]
        if flips:
            target = min(flips, key=lambda s: (-s.level, math.hypot(r.x - s.x, r.y - s.y)))
            return FLIP_TOP + target.id

    # 第一座被翻回时，重新争夺，不依赖上次调用留下的进度。
    i = second if sim.towers[first].top == team else first
    if valid(FLIP_TOP + i):
        return FLIP_TOP + i
    if valid(PLACE_TOP + i):
        return PLACE_TOP + i
    home = r.level == 1 and math.dist((r.x, r.y), TRANSFER[team]) < 1000
    if len(sim.towers[i].blocks) == 2:
        if len(r.items) == sim.cfg.carry_limit:
            return free_slot()
        if valid(PICK_TOP):
            return PICK_TOP
        if i == first and not home and not r.items and valid(PICK_BLOCK):
            return PICK_BLOCK
        return WAIT
    if (not r.items or home) and valid(PICK_BLOCK):
        return PICK_BLOCK
    if valid(PLACE_BLOCK + i):
        return PLACE_BLOCK + i
    return WAIT
