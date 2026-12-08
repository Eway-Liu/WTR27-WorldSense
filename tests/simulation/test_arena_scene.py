import math

import numpy as np
import pygame
import pytest

from common.field import BLUE, RED, SITES
from simulation.arena.sim import Sim
from simulation.frontends.surrogate import SurrogateFrontend
from simulation.scene.arena_scene import ArenaScene, camera_of, scene_z, tower_states
from simulation.scene.sim_field import TOP_BLUE, TowerState

SIZE = (384, 216)


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


def place(sim, team, x, y, level, bearing):
    r = sim.robots[team]
    r.x, r.y, r.level, r.action = x, y, level, None
    r.heading, r.gimbal = (math.cos(bearing), math.sin(bearing)), 0.0


def test_scene_z():
    assert scene_z(1) == 600
    assert scene_z(2) == 900


def test_camera_follows_robot_and_mirrors():
    sim = Sim(seed=0)
    place(sim, RED, -1000.0, 2000.0, 1, 0.4)
    place(sim, BLUE, -1000.0, -2000.0, 1, -0.4)
    red, blue = camera_of(sim, RED), camera_of(sim, BLUE)
    assert (red.x, red.y) == (-1000.0, 2000.0)
    assert (blue.x, blue.y) == (red.x, -red.y)
    assert red.z == pytest.approx(600 + sim.rig.mount_height)
    assert blue.yaw_deg == pytest.approx(-red.yaw_deg)
    assert red.fov_h_deg == pytest.approx(math.degrees(sim.rig.fov_h), abs=0.5)


def test_camera_height_on_l2():
    sim = Sim(seed=0)
    place(sim, RED, 600.0, 1100.0, 2, 0.0)
    assert camera_of(sim, RED).z == pytest.approx(900 + sim.rig.mount_height)


def test_tower_states_map_blocks_and_top():
    sim = Sim(seed=0)
    sim.towers[4].blocks, sim.towers[4].top = [RED, BLUE], BLUE
    states = tower_states(sim)
    assert states[4] == TowerState((RED, BLUE), TOP_BLUE)
    assert states[0] == TowerState((), None)


def test_visible_far_towers_project_into_frame():
    sim = Sim(seed=0)
    scene, front = ArenaScene(), SurrogateFrontend(sim.rig)
    for t in sim.towers:
        t.blocks, t.top = [RED, RED], RED
    checked = 0
    for k in range(16):
        place(sim, RED, -1800.0, 1800.0, 1, k * math.pi / 8)
        cam = camera_of(sim, RED)
        for obs in front.observe(sim, RED)[0].towers:
            s = SITES[obs.site_id]
            if math.hypot(s.x - cam.x, s.y - cam.y) >= 1500:
                assert scene.project_box(sim, RED, *scene.site_box(sim, obs.site_id), SIZE) is not None
                checked += 1
    assert checked > 5


def test_box_behind_camera_returns_none():
    sim = Sim(seed=0)
    place(sim, RED, 0.0, 2200.0, 1, 0.0)   # 朝北
    lo, hi = np.array([-2000.0, 2100.0, 600.0]), np.array([-1800.0, 2300.0, 900.0])
    assert ArenaScene().project_box(sim, RED, lo, hi, SIZE) is None


def test_render_returns_surface_of_size():
    sim = Sim(seed=0)
    sim.transfer[RED]["block"] = 2
    surf = ArenaScene().render(sim, RED, SIZE)
    assert isinstance(surf, pygame.Surface) and surf.get_size() == SIZE


def test_opponent_robot_appears_in_render():
    sim = Sim(seed=0)
    place(sim, RED, -2000.0, 2200.0, 1, -math.pi / 2)   # 朝南看
    place(sim, BLUE, -2000.0, -1000.0, 1, math.pi / 2)
    scene = ArenaScene()
    with_robot = pygame.surfarray.array3d(scene.render(sim, RED, SIZE))
    sim.robots[BLUE].x = 2400.0   # 移出视野
    without = pygame.surfarray.array3d(scene.render(sim, RED, SIZE))
    assert (with_robot != without).any(axis=2).mean() > 0.01
