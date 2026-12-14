"""由仿真真值生成车体自信息 SelfInfo（无噪声）。"""
import math

from common.detections import ActionRecord, Odometry, SelfInfo


class SelfInfoSource:
    """每队保留上次调用的位姿与事件游标。

    里程计位移换到上次调用时的机体坐标系；finished 的 t_start 近似为
    t_end - sim.duration(team, 动作)（失败尝试按 fail_time_ratio 倍，由 duration(("fail", a)) 给出）；
    放块时按事件结束后的塔状态估算耗时，可能略有偏差，下限截到 0。
    Sim 事件以 tick 推进前的 self.t 记账，效果要到下一帧（t + dt）才可见；
    这里把 t_start / t_end 都平移 dt，使 t_end 与首个体现该效果的帧时间一致，
    WorldModel 的"t_end > 帧时刻"判断才不会把它当成已被该帧反映而丢弃。
    """

    def __init__(self):
        self._prev = {}       # team -> (t, x, y, yaw)
        self._held_stone = {}
        self._cursor = {}     # team -> 已消费的 sim.events 条数

    def make(self, sim, team, current, last, gaze):
        r = sim.robots[team]
        yaw = math.atan2(r.heading[1], r.heading[0])
        odo = None
        prev = self._prev.get(team)
        if prev is not None:
            t0, x0, y0, yaw0 = prev
            dx, dy = r.x - x0, r.y - y0
            c, s = math.cos(yaw0), math.sin(yaw0)
            dyaw = (yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi
            odo = Odometry(t0, sim.t, c * dx + s * dy, -s * dx + c * dy, dyaw)
        self._prev[team] = (sim.t, r.x, r.y, yaw)

        start = self._cursor.get(team, 0)
        self._cursor[team] = len(sim.events)
        finished = []
        for t, who, action, ok in sim.events[start:]:
            if who != team:
                continue
            span = sim.duration(team, action if ok else ("fail", action))
            t_end = t + sim.cfg.dt
            finished.append(ActionRecord(action, max(0.0, t_end - span), t_end, ok))

        perf = {k: sim.param(team, k) for k in sim.perf[team]}
        removed = (self._held_stone.get(team, False) or
                   any(f.ok and f.action[0] == "pick_stone" for f in finished)) and not r.stone
        self._held_stone[team] = r.stone
        removed = removed and not any(f.ok and f.action[0] == "stone" for f in finished)
        return SelfInfo(sim.t, team, odo, r.level, r.gimbal, gaze, current, last, finished, perf, removed)
