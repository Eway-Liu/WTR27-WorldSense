"""对手跟踪（设计 7.4）：对方 BR 的常速卡尔曼滤波、数据关联与性能估计。只依赖 common 与 numpy。"""
import math

import numpy as np

from common.config import PERF_KEYS
from common.field import L1_HALF, legal

ACCEL_STD = 1500.0     # mm/s²，过程噪声（白噪声加速度）
MEAS_FLOOR = 25.0      # mm²，量测协方差下限（无噪声前端给的是 0）
LOST_STD = 3000.0      # mm，位置标准差超过此值视为位置未知（约为对方 L1 半场的宽度）
STALE_GROWTH = 0.5     # 跟踪过期后位置标准差的增长速度，按最大速度的倍数（mm/s）
GATE = 50.0            # 马氏距离平方门限，门外的运动物体不关联（除非跟踪已过期）
GATE_MARGIN = 500.0    # mm，或者离预测位置不超过"最大速度 × 间隔 + 此余量"，也关联
STALE = 0.3            # s，超过此时长没有量测时，速度按 VEL_DECAY 衰减（机器人会停下、转弯）
VEL_DECAY = 1.0        # s
REACQUIRE = 2.0        # s，过期不超过此时长后重新看到，用两次目击的位移重置速度
LEGAL_RADIUS = 100.0   # mm，判断运动物体位置是否合法时用的半径（小于车体半径，给检测误差留余量）
CONF_SAMPLES = 3.0     # 性能估计的置信度 = n / (n + CONF_SAMPLES)


class PerfEstimate:
    """对手性能：移动速度取连续目击位移得到的最大速度，动作耗时取观测耗时的平均。"""

    def __init__(self, cfg):
        self.value = {k: float(getattr(cfg, k)) for k in PERF_KEYS}
        self.n = dict.fromkeys(PERF_KEYS, 0)

    def add_speed(self, v):
        key = "robot_speed"
        self.value[key] = max(self.value[key], v) if self.n[key] else v
        self.n[key] += 1

    def add_duration(self, key, d):
        self.n[key] += 1
        self.value[key] += (d - self.value[key]) / self.n[key]

    def conf(self):
        return {k: n / (n + CONF_SAMPLES) for k, n in self.n.items()}


class OpponentTracker:
    """状态 [x, y, vx, vy]（mm、mm/s），协方差 P。"""

    def __init__(self, team, cfg, start=None, start_std=300.0):
        self.team, self.cfg = team, cfg       # team 为对方队伍
        self.s = None
        self.P = None
        self.t = 0.0
        self.level = None
        self.last_seen = None
        self.perf = PerfEstimate(cfg)
        self._prev = None                     # 上一次量测 (t, x, y, level)，估计速度用
        if start is not None:
            self.s = np.array([start[0], start[1], 0.0, 0.0])
            self.P = np.diag([start_std ** 2, start_std ** 2, 1000.0 ** 2, 1000.0 ** 2])
            self.level = 1

    @property
    def known(self):
        return self.s is not None and math.sqrt(max(self.P[0, 0], self.P[1, 1])) <= LOST_STD

    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        self.t = t
        if self.s is None:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        if self.last_seen is not None and t - self.last_seen <= STALE:
            q = ACCEL_STD ** 2
            Q = q * np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0], [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                              [dt ** 3 / 2, 0, dt ** 2, 0], [0, dt ** 3 / 2, 0, dt ** 2]])
            self.s = F @ self.s
            self.P = F @ self.P @ F.T + Q
        else:
            # 过期：速度衰减（机器人会停下、转弯），位置标准差按速度线性增长（加速度模型会按 t^1.5 发散过快）
            a = math.exp(-dt / VEL_DECAY)
            F[2, 2] = F[3, 3] = a
            self.s = F @ self.s
            self.P = F @ self.P @ F.T
            std = math.sqrt(max(self.P[0, 0], self.P[1, 1], 1.0))
            k = ((std + STALE_GROWTH * self.perf.value["robot_speed"] * dt) / std) ** 2
            self.P[:2, :2] *= k
        self.s[:2] = np.clip(self.s[:2], -L1_HALF, L1_HALF)
        vmax = 1.5 * self.perf.value["robot_speed"]
        v = math.hypot(self.s[2], self.s[3])
        if v > vmax:
            self.s[2:] *= vmax / v

    def candidates(self, movers):
        """可能是对方 BR 的运动物体：对方只能在 L1 的对方半场或 L2，TR 在地面上。"""
        return [m for m in movers
                if m.level >= 1 and legal(self.team, m.level, m.x, m.y, LEGAL_RADIUS)]

    def _d2(self, m):
        S = self.P[:2, :2] + np.asarray(m.cov, dtype=float) + MEAS_FLOOR * np.eye(2)
        r = np.array([m.x, m.y]) - self.s[:2]
        return float(r @ np.linalg.solve(S, r))

    def associate(self, movers, t):
        """选出对方 BR 的检测，没有返回 None。跟踪有效时用马氏距离门限排除误检。"""
        cands = self.candidates(movers)
        if not cands:
            return None
        fresh = self.known and self.last_seen is not None and t - self.last_seen <= 1.0
        if not fresh:
            return max(cands, key=lambda m: m.score)
        best = min(cands, key=lambda m: self._d2(m) - 2 * math.log(max(m.score, 1e-6)))
        reach = 1.5 * self.perf.value["robot_speed"] * (t - self.last_seen) + GATE_MARGIN
        near = math.hypot(best.x - self.s[0], best.y - self.s[1]) <= reach
        return best if self._d2(best) <= GATE or near else None

    def update(self, m, t):
        """用一条运动物体检测修正（调用前已 predict 到 t）。"""
        z = np.array([m.x, m.y])
        R = np.asarray(m.cov, dtype=float) + MEAS_FLOOR * np.eye(2)
        prev = self._prev
        gap = None if prev is None or prev[3] != m.level else t - prev[0]
        if gap is not None and STALE < gap <= REACQUIRE:
            # 跟踪过期后重新看到：速度取两次目击的位移 / 间隔，位置直接采用量测
            v = (np.array([m.x - prev[1], m.y - prev[2]]) / gap)
            self.s = np.array([m.x, m.y, *v])
            self.P = np.diag([R[0, 0], R[1, 1], *(np.diag(R) * 2 / gap ** 2 + 200.0 ** 2)])
        elif self.s is None or not self.known:
            self.s = np.array([m.x, m.y, 0.0, 0.0])
            self.P = np.diag([R[0, 0], R[1, 1], 1000.0 ** 2, 1000.0 ** 2])
        else:
            H = np.zeros((2, 4))
            H[0, 0] = H[1, 1] = 1.0
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.s = self.s + K @ (z - H @ self.s)
            self.P = (np.eye(4) - K @ H) @ self.P
        if gap is not None and 0 < gap <= 0.35 and math.hypot(m.x - prev[1], m.y - prev[2]) > 1e-6:
            self.perf.add_speed(math.hypot(m.x - prev[1], m.y - prev[2]) / (t - prev[0]))
        self._prev = (t, m.x, m.y, m.level)
        self.level, self.last_seen, self.t = m.level, t, max(self.t, t)

    def soft_update(self, x, y, std, t):
        """弱位置证据（如推断出对手刚在某塔位动过手）：只在跟踪丢失或很不确定时使用。"""
        if self.s is not None and self.known and math.sqrt(self.P[0, 0]) <= std:
            return
        self.s = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([std ** 2, std ** 2, 500.0 ** 2, 500.0 ** 2])
        self.t = max(self.t, t)
