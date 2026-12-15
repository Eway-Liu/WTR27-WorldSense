"""五色石归属确定后的真值战术。所有时间估计只用于排序，实际导航仍由 Pilot 完成。"""
import math
from copy import copy
from dataclasses import replace

from common.field import SITES, TRANSFER, team_side
from strategy.actions import (FLIP_TOP, PICK_BLOCK, PICK_STONE, PICK_TOP, PLACE_BLOCK, PLACE_TOP,
                              RETURN_BLOCK, RETURN_TOP, WAIT)
from .pilot import WAIT_TIME, primitive, truth_valid

POSTS = ("planner", "builder", "flipper", "denier", "endgame", "lookahead", "adaptive")


def _estimate(sim, team, m):
    """返回预计耗时、分差增量、目标位置和平台。"""
    r, c = sim.robots[team], sim.cfg
    a = primitive(m)
    gain = 0
    if a[0] == "pick":
        pos, level = TRANSFER[team], 1
    else:
        s = SITES[a[1]]
        pos, level = (s.x, s.y), s.level
        if a[0] == "place":
            gain = (c.middle_points if sim.towers[s.id].blocks else c.base_points)[level - 1]
            if level == 2 and r.level == 1 and s.y * team_side(team) > 0:
                level = 1
        else:
            gain = c.top_points[level - 1] * (2 if a[0] == "flip" else 1)
    travel = max(0, math.dist((r.x, r.y), pos) - c.reach) / sim.speed(team)
    if level != r.level:
        travel += sim.duration(team, ("climb",))
    return travel + sim.duration(team, a) + 2 * c.dt, gain, pos, level


def _options(sim, team, left):
    for m in range(PICK_BLOCK, PICK_STONE):
        if truth_valid(sim, team, m):
            cost, gain, pos, level = _estimate(sim, team, m)
            if cost <= left:
                yield m, cost, gain, pos, level


def _project(sim, team, m, pos, level):
    """只复制动作会写的状态，复用仿真的库存、建塔和翻转规则。"""
    nxt = copy(sim)
    nxt.robots = sim.robots.copy()
    r = sim.robots[team]
    nxt.robots[team] = replace(r, x=pos[0], y=pos[1], level=level, items=r.items.copy())
    action = primitive(m)
    if m in (PICK_BLOCK, PICK_TOP):
        nxt.transfer = sim.transfer.copy()
        nxt.transfer[team] = sim.transfer[team].copy()
    else:
        i = action[1]
        nxt.towers = sim.towers.copy()
        tower = sim.towers[i]
        nxt.towers[i] = replace(tower, blocks=tower.blocks.copy())
        nxt.unlocked = sim.unlocked.copy()
    nxt._apply(nxt.robots[team], action)
    return nxt


def _search(sim, team, left, depth=3):
    """三步取料、放置和翻转，最大化预计净分，平分时优先更快完成。"""
    best_gain, best_time, choice = 0, 0., WAIT
    for m, cost, gain, pos, level in _options(sim, team, left):
        opp = sim.robots[1 - team]
        if m >= PLACE_BLOCK and opp.action == primitive(m) and opp.left < cost:
            continue
        if depth > 1:
            nxt = _project(sim, team, m, pos, level)
            extra, elapsed, _ = _search(nxt, team, left - cost, depth - 1)
            gain += extra
            cost += elapsed
        if gain > best_gain or (gain == best_gain and cost < best_time):
            best_gain, best_time, choice = gain, cost, m
    return best_gain, best_time, choice


def _intercept(sim, team, moves):
    """预测对手能最快完成的公共塔操作，能抢先时争同一位置。"""
    other = 1 - team
    opp = sim.robots[other]
    threats = []
    for m, cost, gain, _, _ in moves:
        if not PLACE_BLOCK <= m < FLIP_TOP:
            continue
        i = primitive(m)[1]
        if SITES[i].owner is not None or not truth_valid(sim, other, m):
            continue
        eta = opp.left if opp.action == primitive(m) else opp.left + _estimate(sim, other, m)[0]
        if cost <= eta:
            threats.append((eta, -gain, m))
    return min(threats)[2] if threats else None


def post_move(sim, team, style, planner):
    left = sim.cfg.match_time - sim.t
    if style == "planner" or (style == "endgame" and left > 30):
        return planner(sim, team)
    moves = list(_options(sim, team, left))
    if style == "adaptive":
        scores = sim.scores()
        lead = scores[team] - scores[1 - team]
        swing = 2 * max(sim.cfg.top_points)
        if left <= 30:
            style = "endgame"
        elif lead < -swing / 2:
            style = "flipper"
        elif lead > swing / 2:
            target = _intercept(sim, team, moves)
            if target is not None:
                return target
            style = "builder" if lead > swing else "planner"
        else:
            style = "lookahead"

    if style == "lookahead":
        choice = _search(sim, team, left)[2]
        if choice != WAIT:
            return choice
    if style == "denier":
        target = _intercept(sim, team, moves)
        if target is not None:
            return target
    if style == "builder":
        blocks = [(gain / cost, m) for m, cost, gain, _, _ in moves if PLACE_BLOCK <= m < PLACE_TOP]
        if blocks:
            return max(blocks)[1]
        if any(m == PICK_BLOCK for m, *_ in moves) and any(
                s.owner != 1 - team and len(sim.towers[s.id].blocks) < 2 for s in SITES):
            return PICK_BLOCK
    if style in ("flipper", "endgame"):
        flips = [(gain / cost, m, cost) for m, cost, gain, _, _ in moves if m >= FLIP_TOP]
        if flips:
            _, m, cost = max(flips)
            if style == "endgame":
                # 仅有一次翻转机会时，等到对方来不及再翻回的窗口。
                reply = sim.duration(1 - team, primitive(m))
                slack = left - cost
                if (len(flips) == 1 and reply <= slack < reply + sim.duration(team, primitive(m))
                        and slack > WAIT_TIME + 1):
                    return WAIT
            return m
    choice = planner(sim, team)
    if choice == WAIT and len(sim.robots[team].items) == sim.cfg.carry_limit:
        for m in (RETURN_BLOCK, RETURN_TOP):
            if truth_valid(sim, team, m):
                return m
    return choice
