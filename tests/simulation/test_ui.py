from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pygame
import pytest

from simulation import fonts, ui


@pytest.mark.parametrize("has_system_font", [True, False])
def test_game_starts_with_malformed_windows_font_registry(monkeypatch, tmp_path, has_system_font):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setenv("WINDIR", str(tmp_path))
    monkeypatch.setattr(fonts, "sys", SimpleNamespace(platform="win32"))

    system_font = tmp_path / "Fonts" / "msyh.ttc"
    if has_system_font:
        system_font.parent.mkdir()
        bundled_font = Path(pygame.__file__).with_name(pygame.font.get_default_font())
        copyfile(bundled_font, system_font)

    def broken_registry(*_):
        raise TypeError("expected str, bytes or os.PathLike object, not int")

    loaded = []
    open_font = pygame.font.Font

    def font(path, size):
        loaded.append(path)
        return open_font(path, size)

    monkeypatch.setattr(pygame.font, "match_font", broken_registry)
    monkeypatch.setattr(pygame.font, "Font", font)
    try:
        game = ui.Game("human", "human", seed=0)
        game.update(game.cfg.dt)
        expected = str(system_font) if has_system_font else None
        assert loaded == [expected] * len(game.fonts)
    finally:
        pygame.quit()


def test_font_path_has_chinese_glyphs():
    pygame.font.init()
    path = fonts.font_path()
    if path is None:
        pytest.skip("本机没有中文字体")
    font = pygame.font.Font(path, 17)
    # 缺字形时每个字都画成同一个方块；有中文字形时不同的字渲染结果不同
    glyphs = [pygame.image.tobytes(font.render(c, True, (255, 255, 255)), "RGBA") for c in "相机"]
    assert glyphs[0] != glyphs[1]


def test_ai_intent_shows_macro_and_gaze_names(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import torch

    from strategy.actions import GAZE_PEDESTAL, PICK_BLOCK, Decision, gaze_name, macro_name
    from strategy.model import Net, NetPolicy

    torch.manual_seed(0)
    try:
        # 红方神经网络、蓝方固定的 WorldState 策略：6 s 首批送料前等待，之后拿料；8 s 时应在拿料
        fixed = lambda ws: Decision(PICK_BLOCK if ws.supply.blocks >= 1 else 0, GAZE_PEDESTAL)
        game = ui.Game(("神经网络", NetPolicy(Net(32))), ("fixed", fixed), seed=0)
        for _ in range(80):
            game.update(game.cfg.dt)
            game.draw()
            for c in game.ctrl:
                p = c.pilot
                want = "等待" if p.macro is None else f"{macro_name(p.macro)}  注视 {gaze_name(p.gaze)}"
                assert game._target(c) == want
        assert game._target(game.ctrl[1]) == "PICK_BLOCK  注视 PEDESTAL"
    finally:
        pygame.quit()


def _net():
    import torch

    from strategy.model import Net, NetPolicy
    torch.manual_seed(0)
    return NetPolicy(Net(32))


@pytest.fixture
def headless(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    yield
    pygame.quit()


def test_panel_windows_only_for_worldstate_policy(headless, monkeypatch):
    from simulation.arena.baselines import make
    from simulation.scene.arena_scene import ArenaScene
    game = ui.Game(("神经网络", _net()), ("l2", make("l2")), seed=0)
    assert list(game.panels) == [0] and game.screen.get_width() == ui.W
    game.update(game.cfg.dt)
    game.draw()
    calls = []
    monkeypatch.setattr(ArenaScene, "render", lambda *a, **k: calls.append(1) or pygame.Surface((384, 216)))
    rules = ui.Game(("l2", make("l2")), ("flipper", make("flipper")), seed=0)
    assert rules.panels == {} and rules.screen.get_width() == ui.W
    for _ in range(30):
        rules.update(rules.cfg.dt)
        rules.draw()
    assert not calls


def test_two_nets_get_two_panel_windows(headless):
    game = ui.Game(("a", _net()), ("b", _net()), seed=0)
    assert sorted(game.panels) == [0, 1]
    assert game.panels[0].window.id != game.panels[1].window.id
    for _ in range(20):
        game.update(game.cfg.dt)
        game.draw()
    assert game.panel_lines(0) and game.panel_lines(1)
    assert game.panel_lines(0) != game.panel_lines(1)
    assert game.close_panel(game.panels[1].window) and list(game.panels) == [0]
    game.draw()


def test_panel_labels(headless):
    from simulation.arena.baselines import make
    game = ui.Game(("神经网络", _net()), ("planner", make("planner")), seed=0)
    for _ in range(20):
        game.update(game.cfg.dt)
    lines = game.panel_lines(0)
    assert "检测来源：代理前端（真值）" in lines
    assert any(line.startswith("决策来源：WorldModel → 神经网络") for line in lines)


def test_self_view_frame_text(headless):
    from common.detections import FrameDetections
    from common.worldstate import Holding
    from simulation.arena.baselines import make
    game = ui.Game(("神经网络", _net()), ("planner", make("planner")), seed=0)
    game.update(game.cfg.dt)
    seat = game.ctrl[0].seat
    seat.last_frames = [FrameDetections(game.sim.t, "gimbal", None, [], None, [], [], Holding.known(1, False, False))]
    assert any("看自己" in line for line in game.panel_lines(0))


def test_full_match_smoke(headless):
    from simulation.arena.baselines import make
    game = ui.Game(("神经网络", _net()), ("planner", make("planner")), seed=1)
    while not game.sim.done:
        game.update(game.cfg.dt)
        game.draw()
