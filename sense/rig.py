"""云台相机的安装与性能参数。"""
import math
from dataclasses import dataclass


@dataclass
class CameraRig:
    mount_height: float = 500.0     # mm，相机离地高度
    mount_forward: float = 0.0
    mount_left: float = 0.0
    pan_limit: float = math.pi
    pan_speed: float = math.pi
    pitch: float = 0.0
    fov_v: float = math.radians(42.7)
    aspect: float = 16 / 9
    resolution: tuple = (640, 360)
    rate: float = 10.0
    self_view_pan: float = math.pi  # 看自己手持物时的云台转角（朝后）；必须为 π，仿真据此在 ±π 中取近的一侧

    @property
    def fov_h(self):
        return 2 * math.atan(math.tan(self.fov_v / 2) * self.aspect)
