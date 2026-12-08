"""界面共用的中文字体查找（pygame / matplotlib）。"""
import os
import sys
from pathlib import Path

#: pygame.font.match_font 用的名字（小写去空格），按平台常见程度排列
PYGAME_FONTS = ("pingfangsc", "hiraginosansgb", "stheitimedium", "stheitilight", "heititc",
                "microsoftyahei", "simhei", "notosanscjksc", "notosanscjk", "sourcehansanssc",
                "wenquanyimicrohei", "arialunicodems")
#: matplotlib 的 font.sans-serif 候选
MPL_FONTS = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti", "Arial Unicode MS",
             "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP",
             "Source Han Sans SC", "WenQuanYi Micro Hei", "Droid Sans Fallback", "DejaVu Sans"]
#: 已知的系统字体文件，match_font 找不到时直接用
_FILES = ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
          "/System/Library/Fonts/STHeiti Medium.ttc", "/Library/Fonts/Arial Unicode.ttf",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")


def font_path():
    """返回一个含中文字形的字体文件路径；都找不到时返回 None（pygame 默认字体，中文显示为方块）。"""
    import pygame

    if sys.platform == "win32":
        # Pygame 2.6.1 会把字体注册表里的非字符串值误当成文件名。
        fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
            path = fonts / name
            if path.is_file():
                return str(path)
    try:
        path = pygame.font.match_font(PYGAME_FONTS)
    except TypeError:
        path = None
    if path or sys.platform == "win32":
        return path
    return next((f for f in _FILES if Path(f).is_file()), None)
