"""云台瞄准：把策略给出的注视目标换成给仿真的云台指令。"""
import math

from common.field import PEDESTAL, SITES, TRANSFER, team_side
from strategy.actions import (GAZE_OPP_TRANSFER, GAZE_OPPONENT, GAZE_OWN_TRANSFER, GAZE_PEDESTAL, GAZE_SCAN,
                              GAZE_SELF, GAZE_SITE)


def _bearing(sim, team, p):
    r = sim.robots[team]
    return math.atan2(p[1] - r.y, p[0] - r.x)


def _triangle(phase, limit):
    """周期 4*limit 的三角波，0 起步先升到 +limit，再降到 -limit。"""
    p = phase % (4 * limit)
    if p < limit:
        return p
    if p < 3 * limit:
        return 2 * limit - p
    return p - 4 * limit


def aim(sim, team, ws, gaze, pilot):
    """返回 (绝对方位角或 None, gimbal_self)；None 表示云台保持不动。"""
    if gaze == GAZE_SELF:
        return None, True
    if gaze == GAZE_SCAN:
        rig, r = sim.rig, sim.robots[team]
        limit = min(rig.pan_limit, math.pi - 1e-6)   # 贴着 ±π 但不越过接缝，否则峰值处会折到对侧
        rel = team_side(team) * _triangle(sim.t * rig.pan_speed, limit)  # 蓝方先向反方向扫，两队互为镜像
        return math.atan2(r.heading[1], r.heading[0]) + rel, False
    if gaze == GAZE_OPPONENT:
        o = ws.opponent
        if o.x is None or o.y is None:
            return None, False
        return _bearing(sim, team, (o.x, o.y)), False
    if GAZE_SITE <= gaze < GAZE_PEDESTAL:
        s = SITES[gaze - GAZE_SITE]
        return _bearing(sim, team, (s.x, s.y)), False
    fixed = {GAZE_PEDESTAL: PEDESTAL, GAZE_OWN_TRANSFER: TRANSFER[team], GAZE_OPP_TRANSFER: TRANSFER[1 - team]}
    if gaze in fixed:
        return _bearing(sim, team, fixed[gaze]), False
    # GAZE_AUTO：到了操作位（或动作进行中）看动作目标，赶路时看路线下一点，其余保持不动
    target = pilot.target()
    if target is not None and (sim.robots[team].action is not None or sim.positioned(team, pilot.action)):
        return _bearing(sim, team, target), False
    if pilot.route:
        return _bearing(sim, team, pilot.route[0][2:]), False
    return None, False
