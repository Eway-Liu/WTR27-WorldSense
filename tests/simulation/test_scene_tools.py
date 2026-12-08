import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pygame

from simulation.tools.sim_app import (HEIGHT, WIDTH, C_AXES, C_VISIBLE, POSE_APPLY, TOWER_ALL_EMPTY, Simulation,
                                      ViewCam, camera_button, camera_scene_faces, cycle_tower, draw_hud,
                                      draw_scene, frustum_polys, move_camera, pick_camera, pose_field_rect,
                                      tower_button)
from simulation.scene.camera_frame import render_camera_frame
from simulation.scene.sim_field import (BLUE, RED, RULE_COLORS, TEAM_BLOCK_COLORS, TOP_BLUE, TOP_RED, TOP_SIDE,
                                        Box, Camera, ColoredBox, Field, Ramp, TowerState, field_paint,
                                        parse_tower_states, tower_layers, tower_visibility,
                                        visible_block_surfaces, visible_points)


def visible_boxes(surfaces):
    return {box for box, _ in surfaces}


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(x=0, y=0, height=0, ground_z=0, yaw_deg=0,
                             fov_v_deg=90, aspect=1, near=10, far=1000)

    def test_sky_block_is_centered_on_each_middle_block(self):
        for tower in Field().towers:
            layers = tower_layers(tower)
            self.assertEqual([label for label, _ in layers], ["塔基", "中段", "塔顶", "塔顶"])
            middle = layers[1][1]
            halves = np.array([box.bounds() for _, box in layers[2:]])
            sky = np.array([halves[:, 0].min(axis=0), halves[:, 1].max(axis=0)])
            with self.subTest(tower=tower.name):
                np.testing.assert_allclose(sky[1] - sky[0], [200, 200, 200])
                np.testing.assert_allclose(sky.mean(axis=0)[:2], middle.bounds().mean(axis=0)[:2])
                self.assertEqual(sky[0, 2], middle.z1)
                self.assertEqual(sky[1, 2], tower.z1)

    def test_tower_state_sets_layer_count_and_rule_colors(self):
        field = Field(tower_states={3: TowerState((RED, BLUE), TOP_RED), 7: TowerState()})
        towers = {tower.site: tower for tower in field.towers}
        self.assertEqual(towers[7].z1, towers[7].z0)
        self.assertEqual(tower_layers(towers[7]), [])
        layers = tower_layers(towers[3])
        self.assertEqual([box.color for _, box in layers[:2]], [(223, 34, 34), (50, 0, 255)])
        upper, lower = sorted((box for _, box in layers[2:]), key=lambda box: -box.z0)
        self.assertEqual((upper.color, lower.color), ((223, 34, 34), (50, 0, 255)))
        self.assertEqual(upper.z1 - lower.z0, 200)

        field.set_tower(3, TowerState((BLUE,), TOP_SIDE))
        tower = next(t for t in field.towers if t.site == 3)
        base, *halves = [box for _, box in tower_layers(tower)]
        self.assertEqual(base.color, TEAM_BLOCK_COLORS[BLUE])
        self.assertEqual(tower.z1 - tower.z0, 350 + 200)
        self.assertTrue(all(box.z0 == base.z1 and box.z1 == base.z1 + 200 for box in halves))
        west = max(halves, key=lambda box: box.y0)
        self.assertEqual(west.color, TEAM_BLOCK_COLORS[RED])
        self.assertEqual(len(field.blocks()), 8 * 4 + 3)  # 7 号空，3 号为塔基 + 两半塔顶
        self.assertEqual(tower_visibility(Camera(), towers[7], field)["fraction"], 0.0)

    def test_parse_tower_states(self):
        states = parse_tower_states("all=RR/b, 3=RB/s, 7=")
        self.assertEqual(states[0], TowerState((RED, RED), TOP_BLUE))
        self.assertEqual(states[3], TowerState((RED, BLUE), TOP_SIDE))
        self.assertEqual(states[7], TowerState())
        for bad in ("3=RBR", "3=X", "3=R/x", "12=R", "3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_tower_states(bad)

    def test_cycle_tower_keeps_build_order(self):
        state = TowerState()
        self.assertEqual(cycle_tower(state, 1), state)  # 没有塔基不能放中段
        state = cycle_tower(state, 0)
        self.assertEqual(state.blocks, (RED,))
        state = cycle_tower(cycle_tower(state, 1), 1)
        self.assertEqual(state.blocks, (RED, BLUE))
        self.assertEqual(cycle_tower(state, 0).blocks, (BLUE, BLUE))
        self.assertEqual(cycle_tower(cycle_tower(state, 0), 0).blocks, ())
        tops = [state.top]
        for _ in range(4):
            state = cycle_tower(state, 2)
            tops.append(state.top)
        self.assertEqual(tops, [None, TOP_RED, TOP_BLUE, TOP_SIDE, None])

    def test_central_pedestal_and_stone_pedestal_block_sight(self):
        field = Field()
        camera = Camera(x=0, y=-700, height=400, ground_z=900, yaw_deg=90, pitch_deg=20)
        behind = np.array([[0, 700, 1300], [0, 700, 2300]])  # 视线在基座顶 1700 以上越过
        self.assertEqual(visible_points(camera, behind, field.occluders).tolist(), [False, True])
        stone = Camera(x=4250, y=-1000, height=300, ground_z=0, yaw_deg=90)
        self.assertEqual(visible_points(stone, [[4250, 1000, 300], [4250, 1000, 900]],
                                        field.occluders).tolist(), [False, True])

    def test_l1_fence_blocks_low_sight_except_at_the_transfer_zone(self):
        field = Field()
        for x, expected in ((-1300, True), (0, False), (2000, False)):
            with self.subTest(x=x):
                camera = Camera(x=x, y=3500, height=30, ground_z=600, yaw_deg=-90)
                self.assertEqual(visible_points(camera, [[x, 2500, 630]], field.occluders).tolist(),
                                 [expected])

    def test_scene_uses_rule_colors(self):
        field = Field()
        solids, decals = field_paint(field)
        decal_colors = {color for _, color, _ in decals}
        for name in ("地面区(红)", "地面区(蓝)", "L1 区(红)", "L1 区(蓝)", "建塔处", "启动/重试区(红)",
                     "储存区(蓝)", "L1 公共区", "L1 重试区(蓝)"):
            self.assertIn(RULE_COLORS[name], decal_colors, name)
        self.assertEqual(sum(1 for _, color, _ in decals if color == RULE_COLORS["建塔处"]), 10)
        self.assertIn((field.obstacles[0], RULE_COLORS["中央基座"]), solids)
        colors = {color for _, color in camera_scene_faces(field, field.blocks())}
        self.assertIn(TEAM_BLOCK_COLORS[RED], colors)
        self.assertIn(TEAM_BLOCK_COLORS[BLUE], colors)

    def test_rule_towers_are_placed_on_both_platforms(self):
        field = Field()
        self.assertEqual(len(field.towers), 10)
        l1_centers = {(tower.x0 + 175, tower.y0 + 175) for tower in field.towers if tower.z0 == 600}
        self.assertEqual(l1_centers, {(x, y) for x in (-2700, 2700) for y in (-2700, 0, 2700)})
        l2_centers = {(tower.x0 + 175, tower.y0 + 175) for tower in field.towers if tower.z0 == 900}
        self.assertEqual(l2_centers, {(x, y) for x in (-1250, 1250) for y in (-1250, 1250)})
        self.assertEqual(field.reference_tower().name, "L2 #3")

    def test_ground_approaches_match_the_rule_footprint_and_heights(self):
        field = Field()
        self.assertEqual([(a.ramp.y0, a.ramp.y1) for a in field.approaches],
                         [(3000, 4000), (-4000, -3000)])
        for approach, y in zip(field.approaches, (3500, -3500)):
            self.assertEqual([(s.x0, s.x1, s.z1) for s in approach.steps],
                             [(-2700, -2400, 150), (-2400, -2100, 300), (-2100, -1800, 450)])
            self.assertEqual((approach.transfer.x0, approach.transfer.x1, approach.transfer.z1),
                             (-1800, -800, 600))
            self.assertEqual((approach.ramp.x0, approach.ramp.x1), (-800, 2700))
            self.assertIs(field.platform_at(-2300, y), approach.steps[1])
            self.assertIs(field.platform_at(-2000, y), approach.steps[2])
            self.assertIs(field.platform_at(-1000, y), approach.transfer)
            ramp = field.platform_at(950, y)
            self.assertIs(ramp, approach.ramp)
            self.assertAlmostEqual(ramp.top_at(950, y), 300)

    def test_ramp_occlusion_uses_the_slope_and_not_its_bounding_box(self):
        ramp = Ramp("ramp", 0, 400, 0, 80, 0, 250)
        target_above = Box("above", 340, 360, 120, 140, 160, 200)
        target_below = Box("below", 340, 360, 120, 140, 10, 25)
        cam = Camera(x=350, y=-120, ground_z=0, height=180, yaw_deg=90, near=10)
        self.assertTrue(visible_points(cam, [[350, 120, 180]], [ramp])[0])
        self.assertIn(target_above, visible_boxes(visible_block_surfaces(cam, [target_above], (ramp,))))
        cam.height = 20
        self.assertFalse(visible_points(cam, [[350, 120, 20]], [ramp])[0])
        self.assertNotIn(target_below, visible_boxes(visible_block_surfaces(cam, [target_below], (ramp,))))

    def test_camera_frame_is_upright_and_clips_and_depth_tests_surfaces(self):
        def face(x, bottom, top):
            return np.array([[x, -25, bottom], [x, 25, bottom], [x, 25, top], [x, -25, top]])

        red, blue, green, black = (255, 0, 0), (0, 0, 255), (0, 255, 0), (0, 0, 0)
        self.camera.aspect = 1
        faces = [(face(100, 1, 35), red), (face(200, -65, 65), blue), (face(5, -35, 35), green)]
        frame = render_camera_frame(self.camera, faces, (100, 100), black)
        self.assertEqual(frame.get_at((50, 40))[:3], red)
        self.assertEqual(frame.get_at((50, 55))[:3], blue)
        self.assertEqual(frame.get_at((4, 4))[:3], black)

    def test_partial_surface_without_a_visible_sample_point(self):
        self.camera.fov_v_deg = 5
        target = Box("target", 100, 120, -10, 30, -30, 10)
        self.assertFalse(self.camera.project(target.sample_points())[1].any())
        self.assertEqual(visible_boxes(visible_block_surfaces(self.camera, [target], ())), {target})

    def test_out_of_frame_and_tangent_surfaces(self):
        camera = self.camera
        tan_v = np.tan(np.deg2rad(camera.fov_v_deg / 2))
        boxes = [Box("behind", -120, -100, -15, 15, -15, 15),
                 Box("far", 1001, 1020, -15, 15, -15, 15),
                 Box("outside", 100, 120, -15, 15, 121, 130),
                 Box("tangent", 100, 120, -15, 15, 120 * tan_v, 130)]
        self.assertEqual(visible_block_surfaces(camera, boxes, ()), {})

    def test_multiple_blockers_cover_the_whole_target(self):
        target = Box("target", 100, 120, -20, 20, -20, 20)
        left = Box("left", 50, 60, -20, 0, -20, 20)
        right = Box("right", 50, 60, 0, 20, -20, 20)
        self.assertEqual(visible_boxes(visible_block_surfaces(self.camera, [target, left], ())), {target, left})
        self.assertEqual(visible_boxes(visible_block_surfaces(self.camera, [target, left], (right,))), {left})

    def test_partly_occluded_face_preserves_hidden_region_color(self):
        camera = Camera(x=0, y=0, height=1100, ground_z=0, yaw_deg=0, near=10)
        target = ColoredBox("target", 100, 120, -20, 20, 1080, 1120, color=(150, 120, 90))
        blocker = Box("blocker", 50, 60, -20, 0, 1080, 1120)
        visible = visible_block_surfaces(camera, [target], (blocker,))
        self.assertEqual(list(visible), [(target, 4)])
        vertices = np.vstack(visible[target, 4])
        np.testing.assert_allclose(vertices.min(axis=0), [100, 0, 1080], atol=1e-9)
        np.testing.assert_allclose(vertices.max(axis=0), [100, 20, 1120], atol=1e-9)

        view = ViewCam(np.array([110., 0., 1100.]), distance=300, azimuth_deg=180, elevation_deg=0)
        surface = pygame.Surface((WIDTH, HEIGHT))
        field = Field()
        field.obstacles = ()  # 这里只看方块本身，去掉中央基座
        draw_scene(surface, view, field, {}, [target], visible, None, None)
        pixels, _ = view.project([[100, -10, 1100], [100, 10, 1100]])
        shade = 0.73
        hidden_color = tuple(round(channel * shade) for channel in target.color)
        visible_color = tuple(round(channel * shade) for channel in C_VISIBLE)
        self.assertEqual(surface.get_at(tuple(pixels[0].astype(int)))[:3], hidden_color)
        self.assertEqual(surface.get_at(tuple(pixels[1].astype(int)))[:3], visible_color)

    def test_blocker_before_near_plane_and_blocker_behind_target(self):
        target = Box("target", 100, 120, -20, 20, -20, 20)
        foreground = Box("foreground", 2, 5, -2, 2, -2, 2)
        background = Box("background", 140, 150, -50, 50, -50, 50)
        self.assertEqual(visible_boxes(visible_block_surfaces(self.camera, [target], (background,))), {target})
        self.assertEqual(visible_block_surfaces(self.camera, [target], (foreground,)), {})


class CameraControlsTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(Field(), 1, None)

    def send(self, event_type, now=0, **attrs):
        self.sim.handle_event(pygame.event.Event(event_type, attrs), now)

    def press(self, key, mod=0):
        self.send(pygame.KEYDOWN, key=key, mod=mod)
        self.send(pygame.KEYUP, key=key)

    def click(self, pos):
        self.send(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)
        self.send(pygame.MOUSEBUTTONUP, button=1, pos=pos)

    def enter_pose_field(self, index, text):
        self.click(pose_field_rect(index).center)
        self.send(pygame.TEXTINPUT, text=text)

    def test_camera_count_and_selection(self):
        self.press(pygame.K_KP_PLUS)
        self.assertEqual(len(self.sim.cameras), 1)
        self.press(pygame.K_MINUS)
        self.assertEqual(self.sim.cameras, {})
        self.assertIsNone(self.sim.selected)
        self.press(pygame.K_MINUS)
        self.press(pygame.K_EQUALS)
        self.assertEqual(len(self.sim.cameras), 0)
        for count in range(1, 5):
            self.press(pygame.K_EQUALS, pygame.KMOD_SHIFT)
            self.assertEqual(len(self.sim.cameras), count)
            self.assertIsNone(self.sim.selected)
        self.press(pygame.K_KP_PLUS)
        self.assertEqual(len(self.sim.cameras), 4)

        third = self.sim.cameras[3]
        self.click(camera_button(2).center)
        self.assertEqual(self.sim.selected, 2)
        self.press(pygame.K_KP_MINUS)
        self.assertEqual(set(self.sim.cameras), {1, 3, 4})
        self.press(pygame.K_KP_PLUS)
        self.assertIs(self.sim.cameras[3], third)
        self.click(camera_button(1).center)
        self.click((0, 899))
        self.assertIsNone(self.sim.selected)
        self.press(pygame.K_r)
        self.assertEqual(set(self.sim.cameras), {1})
        self.assertEqual(self.sim.selected, 1)

    def test_selected_camera_pose_and_long_press(self):
        self.sim = Simulation(Field(), 2, None)
        first, second = self.sim.cameras[1], self.sim.cameras[2]
        original = vars(first).copy()
        self.click(camera_button(2).center)
        cases = [(pygame.K_w, "y", 25), (pygame.K_s, "y", -25),
                 (pygame.K_a, "x", -25), (pygame.K_d, "x", 25),
                 (pygame.K_LSHIFT, "height", -10), (pygame.K_TAB, "height", 10),
                 (pygame.K_RSHIFT, "height", 0),
                 (pygame.K_LEFT, "yaw_deg", 2), (pygame.K_RIGHT, "yaw_deg", -2),
                 (pygame.K_UP, "pitch_deg", 1), (pygame.K_DOWN, "pitch_deg", -1)]
        for key, attribute, change in cases:
            with self.subTest(key=key):
                before = getattr(second, attribute)
                self.press(key)
                self.assertAlmostEqual(getattr(second, attribute), before + change)
        self.assertEqual(vars(first), original)

        x = second.x
        self.send(pygame.KEYDOWN, key=pygame.K_d)
        self.sim.repeat_pose_keys(330)
        self.assertEqual(second.x, x + 100)
        self.click((0, 899))
        self.sim.repeat_pose_keys(660)
        self.press(pygame.K_d)
        self.assertEqual(second.x, x + 100)

    def test_dragging_frustum_preserves_grab_offset_and_height(self):
        cam = self.sim.cameras[1]
        rim = frustum_polys(cam)[-1]
        projected = self.sim.view.project(rim.mean(axis=0))[0][0]
        pos = tuple(round(value) for value in projected)
        self.assertEqual(pick_camera(self.sim.view, self.sim.cameras, pos), 1)

        original = cam.position
        self.send(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)
        self.send(pygame.MOUSEMOTION, pos=pos, rel=(0, 0))
        np.testing.assert_allclose(cam.position, original)
        dragged = (pos[0] + 45, pos[1] + 30)
        self.send(pygame.MOUSEMOTION, pos=dragged, rel=(45, 30))
        self.assertGreater(np.linalg.norm(cam.position[:2] - original[:2]), 100)
        self.assertEqual(cam.z, original[2])

    def test_heading_reference_and_wraparound(self):
        cam = self.sim.cameras[1]
        for yaw, direction in [(0, [1, 0, 0]), (90, [0, 1, 0]), (-90, [0, -1, 0])]:
            cam.yaw_deg = yaw
            np.testing.assert_allclose(cam.rotation()[:, 2], direction, atol=1e-12)
        cam.yaw_deg = 179
        self.press(pygame.K_LEFT)
        self.assertEqual(cam.yaw_deg, -179)
        self.press(pygame.K_RIGHT)
        self.assertEqual(cam.yaw_deg, 179)

    def test_absolute_and_relative_heights_update_independently_in_hud(self):
        sim = self.sim
        cam = sim.cameras[1]
        cam.x, cam.y = 1510, 1200
        font = Mock()
        font.render.return_value = pygame.Surface((1, 1))
        surface = pygame.Surface((WIDTH, HEIGHT))

        for x, reference, height in [(1510, "L1 台面", 500), (1485, "L2 台面", 200),
                                     (3500, "地面", 1100)]:
            if x == 1485:
                self.press(pygame.K_a)
            else:
                cam.x = x
            self.assertEqual(cam.x, x)
            self.assertEqual(cam.z, 1100)
            font.render.reset_mock()
            draw_hud(surface, font, sim.field, sim.cameras, 1, 0, len(sim.blocks))
            lines = [call.args[0] for call in font.render.call_args_list]
            self.assertEqual(lines[lines.index("Z (mm)") + 1], "1100")
            self.assertTrue(any(f"相对{reference}高度 {height} mm" in line for line in lines))

        self.assertEqual(sim.field.platform_at(1500, -1500), sim.field.l2)
        self.assertEqual(sim.field.platform_at(3000, 3000), sim.field.l1)

    def test_editing_pose_applies_only_to_selected_camera(self):
        self.sim = Simulation(Field(), 2, None)
        first, second = self.sim.cameras[1], self.sim.cameras[2]
        original_first = vars(first).copy()
        original_second = vars(second).copy()
        self.click(camera_button(2).center)
        self.enter_pose_field(0, "−3200.5")
        self.press(pygame.K_TAB)
        self.send(pygame.TEXTINPUT, text="250.25")
        self.enter_pose_field(2, "125.5")
        self.enter_pose_field(3, "-180")
        self.enter_pose_field(4, "+１２．５")
        self.press(pygame.K_w)
        self.assertEqual(vars(second), original_second)
        self.press(pygame.K_RETURN)
        np.testing.assert_allclose(second.position, [-3200.5, 250.25, 125.5])
        self.assertEqual((second.yaw_deg, second.pitch_deg), (-180, 12.5))
        self.assertEqual(vars(first), original_first)
        self.assertIsNone(self.sim.pose_edit)

    def test_invalid_pose_does_not_apply_and_escape_cancels_edit(self):
        cam = self.sim.cameras[1]
        original = vars(cam).copy()
        self.enter_pose_field(0, "1150")
        self.enter_pose_field(3, "181")
        self.press(pygame.K_RETURN)
        self.assertIn("航向", self.sim.pose_edit.error)
        self.assertEqual(vars(cam), original)
        self.press(pygame.K_ESCAPE)
        self.assertTrue(self.sim.running)
        self.assertIsNone(self.sim.pose_edit)
        self.assertEqual(vars(cam), original)

    def test_pose_input_and_keyboard_respect_local_platform_minimum(self):
        cam = self.sim.cameras[1]
        self.enter_pose_field(0, "3010")
        self.enter_pose_field(1, "0")
        self.enter_pose_field(2, "-20")
        self.click(POSE_APPLY.center)
        self.assertEqual(cam.z, 0)
        self.press(pygame.K_LSHIFT)
        self.assertEqual(cam.z, 0)
        self.press(pygame.K_a)
        self.assertEqual(cam.z, 600)
        self.press(pygame.K_LSHIFT)
        self.assertEqual(cam.z, 600)

        self.enter_pose_field(0, "1510")
        self.press(pygame.K_RETURN)
        self.assertEqual(cam.z, 600)
        self.press(pygame.K_a)
        self.assertEqual(cam.z, 900)
        self.enter_pose_field(2, "850")
        self.press(pygame.K_RETURN)
        self.press(pygame.K_LSHIFT)
        self.assertEqual(cam.z, 900)
        self.press(pygame.K_d)
        self.assertEqual(cam.z, 900)
        self.press(pygame.K_LSHIFT)
        self.assertEqual(cam.z, 890)

    def test_repositioning_on_the_approaches_respects_the_surface(self):
        cam = self.sim.cameras[1]
        for x, y, z in ((-2550, 3500, 150), (-2300, -3500, 300),
                        (-1000, -3500, 600), (950, 3500, 300), (2700, 3500, 0)):
            with self.subTest(x=x, y=y):
                move_camera(self.sim.field, cam, x, y, 0)
                self.assertAlmostEqual(cam.z, z)

    def test_p_saves_the_selected_camera_at_full_size(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            self.sim = Simulation(Field(), 2, None, Path(directory))
            self.click(camera_button(2).center)
            preview = self.sim.selected_preview()
            self.assertIs(self.sim.selected_preview(), preview)
            self.press(pygame.K_UP)
            self.assertIsNot(self.sim.selected_preview(), preview)
            self.press(pygame.K_p)
            self.press(pygame.K_p)
            files = list(Path(directory).glob("camera-2_*.png"))
            self.assertEqual(len(files), 2)
            self.assertTrue(self.sim.capture_status[1])
            capture = pygame.image.load(files[0])
            self.assertEqual(capture.get_size(), (1280, 720))
            self.click((0, 899))
            self.press(pygame.K_p)
            self.assertFalse(self.sim.capture_status[1])
            self.assertEqual(len(list(Path(directory).glob("*.png"))), 2)

    def test_drag_crossing_platform_edge_keeps_grab_position_after_rising(self):
        cam = self.sim.cameras[1]
        move_camera(self.sim.field, cam, 1510, 0, 600)
        start, end = self.sim.view.project([[1510, 0, 600], [1410, 0, 600]])[0]
        start = tuple(round(value) for value in start)
        end = tuple(round(value) for value in end)
        self.send(pygame.MOUSEBUTTONDOWN, button=1, pos=start)
        self.send(pygame.MOUSEMOTION, pos=end)
        self.assertLess(cam.x, 1500)
        self.assertEqual(cam.z, 900)
        position = cam.position
        self.send(pygame.MOUSEMOTION, pos=end)
        np.testing.assert_allclose(cam.position, position)

    def test_c_toggles_rendered_world_axes(self):
        font = Mock()
        font.render.return_value = pygame.Surface((1, 1))
        surface = pygame.Surface((WIDTH, HEIGHT))
        self.assertFalse(self.sim.show_axes)
        self.press(pygame.K_c)
        self.assertTrue(self.sim.show_axes)
        self.sim.draw(surface, font)
        for color in C_AXES:
            self.assertTrue(np.any(np.all(pygame.surfarray.array3d(surface) == color, axis=2)))
        self.press(pygame.K_c)
        self.assertFalse(self.sim.show_axes)
        self.sim.draw(surface, font)
        for color in C_AXES:
            self.assertFalse(np.any(np.all(pygame.surfarray.array3d(surface) == color, axis=2)))

    def test_visibility_union_updates_on_pose_changes_and_removal(self):
        north = Box("north", 1800, 2000, -20, 20, 1100, 1200)
        south = Box("south", -2000, -1800, -20, 20, 1100, 1200)
        self.sim.field.obstacles = ()  # 相机放在原点，去掉中央基座
        self.sim.blocks = [north, south]
        self.sim.cameras[1] = Camera(x=0, y=0, yaw_deg=0)
        self.assertEqual(visible_boxes(self.sim.visible_union()), {north})
        self.sim.cameras[2] = Camera(x=0, y=0, yaw_deg=180)
        self.assertEqual(visible_boxes(self.sim.visible_union()), {north, south})
        self.sim.cameras[1].yaw_deg = 180
        self.assertEqual(visible_boxes(self.sim.visible_union()), {south})
        for slot in (1, 2):
            self.click(camera_button(slot).center)
            self.press(pygame.K_MINUS)
        self.assertEqual(self.sim.visible_union(), {})

    def test_two_cameras_keep_both_visible_patches_on_the_same_face(self):
        target = Box("target", 100, 120, -20, 20, 1090, 1110)
        self.sim.field.obstacles = ()  # 相机放在原点，去掉中央基座
        self.sim.blocks = [target]
        self.sim.cameras = {
            slot: Camera(x=0, y=0, yaw_deg=yaw, fov_v_deg=2, aspect=1, near=10)
            for slot, yaw in ((1, -5), (2, 5))
        }
        patches = self.sim.visible_union()[target, 4]
        self.assertEqual(len(patches), 2)
        self.assertLess(patches[0][:, 1].max(), 0)
        self.assertGreater(patches[1][:, 1].min(), 0)


if __name__ == "__main__":
    unittest.main()


class TowerPanelTests(unittest.TestCase):
    def test_clicking_tower_buttons_changes_the_scene(self):
        sim = Simulation(Field(), 1, None)
        before = len(sim.blocks)
        click = lambda rect: sim.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                                                 pos=rect.center), 0)
        click(tower_button(3, 2))
        self.assertEqual(sim.field.tower_states[3].top, TOP_BLUE)  # 默认红面朝上
        self.assertEqual(sim.selected, 1)  # 点面板不影响相机选择
        click(tower_button(3, 0))
        self.assertEqual(sim.field.tower_states[3].blocks, (BLUE, RED))
        click(tower_button(3, 0))
        self.assertEqual(sim.field.tower_states[3].blocks, ())
        self.assertEqual(len(sim.blocks), before - 2)
        click(TOWER_ALL_EMPTY)
        self.assertEqual(sim.blocks, [])
        self.assertIsNone(sim.preview_key)
