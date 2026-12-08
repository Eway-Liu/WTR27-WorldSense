"""本机定位：融合定位观测与里程计，给出本机位姿估计。

阶段 1 简化版：定位观测直接采用，两次定位之间用里程计推算。阶段 2 换成滤波器（EKF 或粒子滤波），接口不变。
只依赖 common（与 numpy）。
"""
import math

import numpy as np

from common.detections import Localization, Odometry

ODOMETRY_TOLERANCE = 0.5   # s，里程计比已积分时刻早超过此值则丢弃


class Localizer:
    def __init__(self, start):
        self.x, self.y, self.yaw = start
        self.cov = np.zeros((3, 3))
        self._pose_t = -math.inf   # 最近一次采用的定位观测时刻
        self._odo_t1 = -math.inf   # 已积分里程计的结束时刻

    def observe(self, loc: Localization | None) -> None:
        """采用不早于已有信息的定位观测；更旧的观测会把已积分的运动倒回去，丢弃。"""
        if loc is not None and loc.t >= max(self._pose_t, self._odo_t1):
            self.x, self.y, self.yaw = loc.x, loc.y, loc.yaw
            self.cov = np.array(loc.cov, dtype=float)
            self._pose_t = loc.t

    def odometry(self, odo: Odometry | None) -> None:
        if odo is None or odo.t0 < self._odo_t1 - ODOMETRY_TOLERANCE:
            return
        # 与定位部分重叠时，只积分定位时刻之后的那一段（按时间线性折算）
        span = odo.t1 - odo.t0
        frac = 1.0 if span <= 0 else min(1.0, max(0.0, (odo.t1 - max(odo.t0, self._pose_t)) / span))
        if frac > 0:
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.x += frac * (c * odo.dx - s * odo.dy)
            self.y += frac * (s * odo.dx + c * odo.dy)
            self.yaw += frac * odo.dyaw
        self._odo_t1 = max(self._odo_t1, odo.t1)

    def estimate(self, t: float) -> Localization:
        """时刻 t 的位姿估计（交给决策层的 WorldModel）。"""
        return Localization(t, self.x, self.y, self.yaw, self.cov.copy())
