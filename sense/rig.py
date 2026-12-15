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
    # 彩色相机内参（实测标定，像素）
    resolution: tuple = (1280, 720)
    fx: float = 921.8589
    fy: float = 922.1500
    cx: float = 638.1446
    cy: float = 373.7441
    rate: float = 10.0
    self_view_pan: float = math.pi  # 看自己手持物时的云台转角（朝后）；必须为 π，仿真据此在 ±π 中取近的一侧

    def position(self, x, y, heading):
        """机体位于 (x, y)、车头单位向量为 heading 时，相机的平面位置。"""
        (hx, hy), f, l = heading, self.mount_forward, self.mount_left
        return x + f * hx - l * hy, y + f * hy + l * hx

    # 视场由内参算出（含主点偏移）：水平 69.54°，竖直 42.64°
    @property
    def fov_h(self):
        return math.atan(self.cx / self.fx) + math.atan((self.resolution[0] - self.cx) / self.fx)

    @property
    def fov_v(self):
        return math.atan(self.cy / self.fy) + math.atan((self.resolution[1] - self.cy) / self.fy)

    @property
    def aspect(self):
        return self.resolution[0] / self.resolution[1]
