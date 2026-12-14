"""对战界面的感知面板：神经网络一方的"相机画面 → 检测 → WorldModel → 决策"，每个神经网络一方一个独立窗口。

相机画面由场地模型渲染，只用于显示；检测来自代理前端（真值）。视觉部分接入后，前端若带
last_image 属性就直接显示那张图，检测叠加和其余部分不变。
"""
import math

import numpy as np
import pygame
from pygame._sdl2 import video

from common.field import SITES
from common.rules import TOWER_STATES
from common.worldstate import FORECAST_SECONDS, INTENT_KINDS, INTENT_OTHERS

from .scene.arena_scene import ArenaScene, scene_z

WIDTH, HEIGHT = 440, 700    # 面板窗口尺寸
BG = (28, 30, 36)
RENDER = (384, 216)         # 相机画面渲染尺寸
SHOW = (420, 236)           # 放大后显示尺寸
FRAME_PERIOD = 0.1          # s，相机 10 Hz
STALE = 10.0                # s，塔多久没看到算陈旧
INK, DIM, WARN = (235, 235, 235), (150, 150, 155), (255, 230, 90)
TEAM = ("红", "蓝")
LAYER = ("无", "红", "蓝")
TOP_FACE = ("无", "红面", "蓝面", "侧面")


def frame_image(seat, scene, sim, team):
    """相机画面：前端带图像（视觉接入后）就用它，否则用场地模型渲染。"""
    img = getattr(seat.frontend, "last_image", None)
    return img if img is not None else scene.render(sim, team, RENDER)


def tower_name(state):
    blocks, top = TOWER_STATES[state]
    if not blocks:
        return "空"
    s = "".join(TEAM[b] for b in blocks)
    return s + (f"+{TEAM[top]}顶" if top is not None else "")


def intent_name(i):
    n = len(SITES)
    if i < len(INTENT_KINDS) * n:
        kind, site = divmod(i, n)
        return f"{('放地块', '放天空块', '翻转')[kind]}#{site}"
    return {"pick": "拿料", "return": "还料", "pick_stone": "接五色石", "place_stone": "放五色石",
            "other": "其他"}[INTENT_OTHERS[i - len(INTENT_KINDS) * n]]


def _argmax(p):
    i = int(np.argmax(p))
    return i, float(p[i])


class PerceptionPanel:
    def __init__(self):
        self.scene = ArenaScene()
        self.image, self.image_key = None, None

    # ---------- 检测 ----------

    def detections(self, sim, seat, team):
        """本 tick 检测帧 → ([(场景包围盒 lo, hi, 标签)], [不画框的说明])。"""
        boxes, notes = [], []
        for f in seat.last_frames:
            if f.self_holding is not None:
                h = f.self_holding
                notes.append(f"看自己：地块×{int(np.argmax(h.blocks))}  天空块×{int(h.top > 0.5)}"
                             f"  五色石×{int(h.stone > 0.5)}")
            for t in f.towers:
                (b, pb), (m, pm), (tp, pt) = _argmax(t.base), _argmax(t.middle), _argmax(t.top)
                label = f"#{t.site_id} {LAYER[b]}/{LAYER[m]}/{TOP_FACE[tp]} {min(pb, pm, pt):.2f}"
                boxes.append((*self.scene.site_box(sim, t.site_id), label, f"#{t.site_id}"))
            if f.pedestal is not None:
                i, p = _argmax(f.pedestal.probs)
                boxes.append((*self.scene.pedestal_box(), f"基座 {LAYER[i]} {p:.2f}", "基座"))
            for tr in f.transfers:
                nb, nt = int(np.argmax(tr.blocks)), int(np.argmax(tr.tops))
                label = f"传递区({TEAM[tr.owner]}) 地块×{nb} 天空块×{nt}" + (" 五色石" if tr.stone > 0.5 else "")
                boxes.append((*self.scene.transfer_box(tr.owner), label, f"传递区({TEAM[tr.owner]})"))
            for mv in f.movers:
                rad, z0 = sim.cfg.robot_radius, scene_z(mv.level or 1)
                lo, hi = np.array([mv.x - rad, mv.y - rad, z0]), np.array([mv.x + rad, mv.y + rad, z0 + 450])
                boxes.append((lo, hi, "对手", "对手"))
        return boxes, notes

    # ---------- 文字 ----------

    def rows(self, sim, seat, team, intent):
        """面板文字 [(文本, 颜色)]，自上而下：检测说明、WorldModel、决策。"""
        out = [("检测来源：代理前端（真值）", DIM)]
        _, notes = self.detections(sim, seat, team)
        out += [(n, WARN) for n in notes]
        ws = seat.ws
        out.append(("WorldModel", DIM))
        for site, tb in zip(SITES, ws.towers):
            i, p = _argmax(tb.probs)
            seen = "未看到" if tb.last_seen is None else f"{ws.t - tb.last_seen:4.0f}s 前"
            stale = tb.last_seen is None or ws.t - tb.last_seen > STALE
            out.append((f"#{site.id} {tower_name(i):<8} {p:4.2f}   {seen}", DIM if stale else INK))
        o = ws.opponent
        if o.x is None:
            out.append(("对手：位置未知", DIM))
        else:
            std = math.sqrt(max(np.trace(o.pos_cov) / 2, 0.0)) if o.pos_cov is not None else 0.0
            seen = ("可见" if o.visible else "未看到（开局估计）" if o.last_seen is None
                    else f"{ws.t - o.last_seen:.0f}s 前看到")
            out.append((f"对手：({o.x / 1000:.1f}, {o.y / 1000:.1f}) m ±{std / 1000:.2f}  {seen}", INK))
        top3 = np.argsort(-o.intent)[:3]
        out.append(("规则估计 " + "  ".join(f"{intent_name(i)} {o.intent[i]:.2f}" for i in top3), INK))
        if seat.forecast is not None:
            probs, delay, win = seat.forecast
            idx, prob = _argmax(probs)
            target = "无交互" if idx == len(probs) - 1 else f"{intent_name(idx)} 约{delay:.1f}s"
            out.append((f"决策时预测 {FORECAST_SECONDS:g}s 内 {target} {prob:.0%}  胜率 {win:.0%}", INK))
        out.append((f"期望比分 {ws.score[0]:.0f} : {ws.score[1]:.0f}  ±{ws.score_std:.0f}", INK))
        out.append((f"本方传递区（估计）地块 {ws.supply.blocks:.1f}  天空块 {ws.supply.tops:.1f}", INK))
        out.append(("决策来源：WorldModel → 神经网络", DIM))
        out.append((f"决策：{intent}", WARN))
        return out

    # ---------- 绘制 ----------

    def camera(self, sim, seat, team):
        """相机画面，按仿真时间每 FRAME_PERIOD 最多更新一次（暂停时不重渲染）。"""
        key = (team, math.floor(sim.t / FRAME_PERIOD + 1e-6))
        if self.image is None or key != self.image_key:
            self.image, self.image_key = frame_image(seat, self.scene, sim, team), key
        return self.image

    def draw(self, screen, text, x, sim, seat, team, name, intent):
        """在 x 起的一列里画面板。text(s, x, y, size, col) 为界面的写字函数。"""
        y = 16
        text(f"{TEAM[team]}方（{name}）相机画面", x, y, 17, INK)
        y += 26
        img = pygame.transform.smoothscale(self.camera(sim, seat, team), SHOW)
        boxes, _ = self.detections(sim, seat, team)
        k = SHOW[0] / RENDER[0]
        labels, outside = [], []
        for lo, hi, label, short in boxes:
            rect = self.scene.project_box(sim, team, lo, hi, RENDER)
            if rect is None:
                outside.append(short)
                continue
            r = pygame.Rect(round(rect.x * k), round(rect.y * k), round(rect.w * k), round(rect.h * k))
            pygame.draw.rect(img, WARN, r, 2)
            labels.append((label, r))
        screen.blit(img, (x, y))
        for label, r in labels:   # 标签不超出画面右边
            width = sum(14 if ord(c) > 127 else 8 for c in label)   # 14 号字的大致宽度
            text(label, x + max(min(r.x + 3, SHOW[0] - width), 0), y + max(r.y - 16, 0), 14, WARN)
        if outside:
            text("画面外：" + " ".join(outside), x + 4, y + SHOW[1] - 18, 14, DIM)
        y += SHOW[1] + 8
        for s, col in self.rows(sim, seat, team, intent):
            big = s in ("WorldModel",) or s.startswith("决策：")
            text(s, x, y, 17 if big else 14, col)
            y += 23 if big else 19


class PanelWindow:
    """一个神经网络一方的感知面板窗口（主窗口之外的第二个 SDL 窗口）。"""

    def __init__(self, team, title, fonts, position=None):
        self.team, self.fonts = team, fonts
        self.panel = PerceptionPanel()
        self.window = video.Window(title, size=(WIDTH, HEIGHT))
        if position is not None:
            self.window.position = position
        self.renderer = video.Renderer(self.window)
        self.surface = pygame.Surface((WIDTH, HEIGHT))

    def text(self, s, x, y, size=17, col=INK):
        img = self.fonts[size].render(s, True, col)
        self.surface.blit(img, (x, y))
        return img.get_width()

    def show(self, sim, seat, name, intent):
        """画一帧；seat 为 None（第一个 tick 之前）时只清屏。"""
        self.surface.fill(BG)
        if seat is not None:
            self.panel.draw(self.surface, self.text, 10, sim, seat, self.team, name, intent)
        texture = video.Texture.from_surface(self.renderer, self.surface)
        self.renderer.clear()
        texture.draw()
        self.renderer.present()

    def owns(self, window):
        return window is not None and getattr(window, "id", None) == self.window.id

    def close(self):
        self.window.destroy()
