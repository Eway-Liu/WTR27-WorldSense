import math

import numpy as np

from common.detections import Localization, Odometry
from sense.localizer import Localizer


def loc(t, x=0.0, y=0.0, yaw=0.0):
    return Localization(t, x, y, yaw, np.eye(3))


def test_pose_from_localization_then_odometry():
    lz = Localizer((0.0, 0.0, 0.0))
    lz.observe(loc(1.0))
    lz.odometry(Odometry(1.0, 1.1, 100.0, 0.0, 0.0))
    est = lz.estimate(1.1)
    assert abs(est.x - 100.0) < 1e-9 and abs(est.y) < 1e-9 and est.t == 1.1
    lz.observe(loc(2.0, yaw=math.pi / 2))
    lz.odometry(Odometry(2.0, 2.1, 100.0, 0.0, 0.1))
    est = lz.estimate(2.1)
    assert abs(est.y - 100.0) < 1e-9 and abs(est.yaw - (math.pi / 2 + 0.1)) < 1e-9


def test_late_odometry_is_dropped():
    lz = Localizer((0.0, 0.0, 0.0))
    lz.odometry(Odometry(4.9, 5.0, 10.0, 0.0, 0.0))
    x = lz.estimate(5.0).x
    lz.odometry(Odometry(4.0, 4.1, 100.0, 0.0, 0.0))
    assert lz.estimate(5.1).x == x


def test_partially_overlapping_odometry_is_scaled():
    lz = Localizer((0.0, 0.0, 0.0))
    lz.observe(loc(1.0))
    lz.odometry(Odometry(0.8, 1.2, 100.0, 0.0, 0.0))
    assert abs(lz.estimate(1.2).x - 50.0) < 1e-9   # 只有 1.0~1.2 一半有效


def test_stale_localization_does_not_rewind_pose():
    lz = Localizer((0.0, 0.0, 0.0))
    lz.odometry(Odometry(1.9, 2.0, 100.0, 0.0, 0.0))
    x = lz.estimate(2.0).x
    lz.observe(loc(1.5))
    assert lz.estimate(2.0).x == x


def test_estimate_is_a_copy():
    lz = Localizer((0.0, 0.0, 0.0))
    lz.observe(loc(1.0))
    est = lz.estimate(1.0)
    est.cov[:] = 9
    assert lz.estimate(1.0).cov[0, 0] == 1.0
