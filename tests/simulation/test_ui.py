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
