"""透视投影和深度缓冲，用于相机预览和 PNG 导出。"""

import numpy as np
import pygame

from simulation.scene.sim_field import Camera, clip_camera_face


def _draw_triangle(image, depth_buffer, points, inverse_depth, color):
    """按像素中心光栅化，在线性屏幕坐标中插值 1/Z。"""
    height, width = depth_buffer.shape
    x0, y0 = np.maximum(np.ceil(points.min(axis=0) - 0.5).astype(int), 0)
    x1, y1 = np.minimum(np.floor(points.max(axis=0) - 0.5).astype(int), (width - 1, height - 1))
    if x1 < x0 or y1 < y0:
        return
    a, b, c = points
    ab, ac = b - a, c - a
    area = ab[0] * ac[1] - ab[1] * ac[0]
    if abs(area) < 1e-9:
        return
    x = np.arange(x0, x1 + 1)[None, :] + 0.5 - a[0]
    y = np.arange(y0, y1 + 1)[:, None] + 0.5 - a[1]
    weight_b = (x * ac[1] - y * ac[0]) / area
    weight_c = (ab[0] * y - ab[1] * x) / area
    weight_a = 1 - weight_b - weight_c
    depth = weight_a * inverse_depth[0] + weight_b * inverse_depth[1] + weight_c * inverse_depth[2]
    rows, cols = slice(y0, y1 + 1), slice(x0, x1 + 1)
    current = depth_buffer[rows, cols]
    front = (weight_a >= -1e-9) & (weight_b >= -1e-9) & (weight_c >= -1e-9) & (depth > current)
    current[front] = depth[front]
    image[rows, cols][front] = color


def render_camera_frame(camera: Camera, faces, size: tuple[int, int], background) -> pygame.Surface:
    """用相机光心和视场渲染场地表面，不包含观察界面中的标注。"""
    width, height = size
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = background
    depths = np.zeros((height, width), dtype=np.float64)
    origin, rotation = camera.position, camera.rotation()
    normals, offsets = camera.frustum_planes()
    for face, color in faces:
        points = clip_camera_face((face - origin) @ rotation, normals, offsets)
        if len(points) < 3:
            continue
        pixels = camera.image_points(points, size)
        inverse_depth = 1 / points[:, 2]
        for i in range(1, len(points) - 1):
            triangle = [0, i, i + 1]
            _draw_triangle(image, depths, pixels[triangle], inverse_depth[triangle], color)
    return pygame.surfarray.make_surface(image.swapaxes(0, 1))
