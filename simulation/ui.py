"""pygame 对战界面：人工操作一台 BR 对抗策略驱动的 BR，或观看两个策略对战。

按键：WASD 移动，E 交互（拿地块 / 放置 / 五色石），R 拿天空块，F 翻转塔顶，
空格 上下 L2，P 暂停，回车 重新开始，Esc 退出。
"""
import math
import random

import pygame
from pygame._sdl2 import video

from common.config import Config
from common.field import BLUE, FENCE, L1_HALF, L2_HALF, PEDESTAL, PEDESTAL_R, RED, SITE, SITES, TRANSFER, team_side
from common.rules import BLOCK, TOP
from strategy.actions import gaze_name, macro_name

from .arena.match import Agent
from .arena.pilot import primitive
from .arena.sim import Command, Sim
from .fonts import font_path
from .panel import WIDTH as PANEL_W, PanelWindow

W, H = 1200, 700
S = 0.086                   # 像素 / mm
VX, VY = 4300, 3400         # 视野东西半宽、南北半高（mm）
OX, OY = 16, 96
PANEL_X = OX + int(2 * VX * S) + 20

TEAM_COL = ((223, 34, 34), (50, 70, 255))
TEAM_LIGHT = ((240, 150, 140), (140, 170, 245))
TEAM_NAME = ("红方", "蓝方")
BG, INK, DIM = (28, 30, 36), (235, 235, 235), (150, 150, 155)
GOLD = (218, 165, 32)


def w2s(x, y):
    """场地坐标（mm，+X 正北、+Y 正西）-> 屏幕像素，北在上、西在左。"""
    return OX + (VX - y) * S, OY + (VY - x) * S


def wrect(x0, y0, x1, y1):
    a, b = w2s(max(x0, x1), max(y0, y1))
    return pygame.Rect(a, b, abs(y1 - y0) * S, abs(x1 - x0) * S)


def label(a):
    kind = a[0]
    if kind == "fail":
        return label(a[1]) + "（失败）"
    if kind == "pick":
        return "拿地块" if a[1] == BLOCK else "拿天空块"
    if kind == "return":
        return "还地块" if a[1] == BLOCK else "还天空块"
    if kind in ("place", "top", "flip"):
        return {"place": "放地块 → {}号", "top": "放天空块 → {}号", "flip": "翻转{}号塔顶"}[kind].format(a[1])
    return {"pick_stone": "接五色石", "stone": "安放五色石", "climb": "上/下 L2",
            "arrive": "入场", "discard": "丢弃地块"}[kind]


def options(sim, team):
    """人工操作当前可用的交互：{按键: 原子动作}。E 取离得最近的目标。不要求车头已对准，执行前会自动转向。"""
    r = sim.robots[team]
    if r.action is not None:
        return {}
    out, e = {}, []
    dist = lambda p: math.hypot(r.x - p[0], r.y - p[1])
    for a, p in ((("stone",), PEDESTAL), (("pick_stone",), (-9, -9)),
                 (("pick", BLOCK), TRANSFER[team])):
        if sim.can(team, a, False):
            e.append((dist(p) if a[0] != "pick_stone" else -1, a))
    flips = []
    for s in SITES:
        for kind in ("top", "place"):
            if sim.can(team, (kind, s.id), False):
                e.append((dist((s.x, s.y)), (kind, s.id)))
        if sim.can(team, ("flip", s.id), False):
            flips.append((dist((s.x, s.y)), ("flip", s.id)))
    if e:
        out[pygame.K_e] = min(e)[1]
    if sim.can(team, ("pick", TOP), False):
        out[pygame.K_r] = ("pick", TOP)
    if flips:
        out[pygame.K_f] = min(flips)[1]
    if sim.can(team, ("climb",), False):
        out[pygame.K_SPACE] = ("climb",)
    return out


KEY_NAME = {pygame.K_e: "E", pygame.K_r: "R", pygame.K_f: "F", pygame.K_SPACE: "空格"}
# W/S/A/D = 北/南/西/东，即 +X/−X/+Y/−Y
MOVE = {pygame.K_w: (1, 0), pygame.K_s: (-1, 0), pygame.K_a: (0, 1), pygame.K_d: (0, -1)}


class Human:
    name = "人工"

    def __init__(self, team):
        self.team = team
        self.queued = None

    def command(self, sim, held):
        opts = options(sim, self.team)
        r = sim.robots[self.team]
        if r.action is None and self.queued is not None:
            key, self.queued = self.queued, None
            if key in opts:
                a = opts[key]
                if sim.facing(self.team, a):
                    return Command(action=a)
                self.queued = key   # 先原地转向目标，转到位后再执行
                p = sim.action_point(self.team, a)
                return Command(face=math.atan2(p[1] - r.y, p[0] - r.x))
        return Command(move=(sum(MOVE[k][0] for k in held if k in MOVE),
                             sum(MOVE[k][1] for k in held if k in MOVE)))


class Game:
    def __init__(self, red, blue, cfg=None, seed=None, speed=1.0, perf=(1.0, 1.0)):
        """red / blue: "human" 或 (名字, 策略函数)。perf 为两队 BR 的性能系数（一个数或 {参数名: 系数}）。"""
        self.spec, self.cfg, self.seed, self.speed = (red, blue), cfg or Config(), seed, speed
        self.perf = perf
        pygame.init()
        pygame.display.set_caption("WTR27-WorldSense demo")
        # 感知面板只给 WorldState 策略一方（神经网络）；人工与真值规则基线不显示
        self.ws_teams = [t for t, s in enumerate(self.spec)
                         if s != "human" and not getattr(s[1], "uses_truth", False)]
        self.screen = pygame.display.set_mode((W, H))
        path = font_path()
        self.fonts = {n: pygame.font.Font(path, n) for n in (14, 17, 22, 40)}
        self.panels = {t: PanelWindow(t, f"{TEAM_NAME[t]}（{self.spec[t][0]}）感知", self.fonts,
                                      self._panel_position(i, len(self.ws_teams)))
                       for i, t in enumerate(self.ws_teams)}
        self.field = self._field()
        self.held = set()
        self.reset()

    def reset(self):
        seed = self.seed if self.seed is not None else random.randrange(1 << 30)
        self.sim = Sim(self.cfg, seed, self.perf)
        self.ctrl = [Human(t) if s == "human" else Agent(t, s[1], seed * 2 + t)
                     for t, s in enumerate(self.spec)]
        self.names = ["人工" if s == "human" else s[0] for s in self.spec]
        self.acc, self.paused = 0.0, False
        self.prev = [(r.x, r.y) for r in self.sim.robots]

    # ---------- 逻辑 ----------

    def handle(self, ev):
        if ev.type == pygame.KEYDOWN:
            self.held.add(ev.key)
            if ev.key == pygame.K_p:
                self.paused = not self.paused
            elif ev.key == pygame.K_RETURN:
                self.reset()

            elif ev.key in KEY_NAME:
                for c in self.ctrl:
                    if isinstance(c, Human):
                        c.queued = ev.key
        elif ev.type == pygame.KEYUP:
            self.held.discard(ev.key)

    def update(self, dt):
        if self.paused or self.sim.done:
            return
        self.acc += dt * self.speed
        while self.acc >= self.cfg.dt and not self.sim.done:
            self.acc -= self.cfg.dt
            self.prev = [(r.x, r.y) for r in self.sim.robots]
            for c in self.ctrl:
                if not isinstance(c, Human):
                    c.decide(self.sim)
            self.sim.step({c.team: c.command(self.sim, self.held) if isinstance(c, Human)
                           else c.command(self.sim) for c in self.ctrl})

    # ---------- 绘制 ----------

    def text(self, s, x, y, size=17, col=INK, center=False):
        img = self.fonts[size].render(s, True, col)
        self.screen.blit(img, img.get_rect(center=(x, y)) if center else (x, y))
        return img.get_width()

    def _field(self):
        f = pygame.Surface((W, H))
        f.fill(BG)
        f.fill((70, 52, 52), wrect(-VY, 0, VY, VX))
        f.fill((48, 58, 74), wrect(-VY, -VX, VY, 0))
        for team, ramp, stair, zone in ((RED, (200, 150, 140), (235, 180, 160), (245, 170, 60)),
                                        (BLUE, (130, 180, 200), (150, 215, 220), (60, 170, 245))):
            m = team_side(team)
            f.fill(ramp, wrect(-800, m * 3000, 2700, m * 4000))
            f.fill(zone, wrect(-1800, m * 3000, -800, m * 4000))
            f.fill(stair, wrect(-2700, m * 3000, -1800, m * 4000))
        f.fill((235, 180, 160), wrect(-L1_HALF, 0, L1_HALF, L1_HALF))
        f.fill((150, 215, 220), wrect(-L1_HALF, -L1_HALF, L1_HALF, 0))
        for sx in (-1, 1):
            f.fill((245, 240, 200), wrect(sx * 2200, -500, sx * (L1_HALF - FENCE), 500))
        pygame.draw.line(f, (120, 120, 115), w2s(-L1_HALF, 0), w2s(L1_HALF, 0), 3)
        pygame.draw.rect(f, (90, 60, 30), wrect(-L1_HALF, -L1_HALF, L1_HALF, L1_HALF), 4)
        f.fill((190, 190, 185), wrect(-L2_HALF, -L2_HALF, L2_HALF, L2_HALF))
        pygame.draw.rect(f, (110, 110, 105), wrect(-L2_HALF, -L2_HALF, L2_HALF, L2_HALF), 2)
        for s in SITES:
            f.fill((40, 100, 50), wrect(s.x - SITE / 2, s.y - SITE / 2, s.x + SITE / 2, s.y + SITE / 2))
        return f

    def _tower(self, site, tw):
        cx, cy = w2s(site.x, site.y)
        for owner, size in zip(tw.blocks, (440, 310)):
            r = pygame.Rect(0, 0, size * S, size * S)
            r.center = (cx, cy)
            pygame.draw.rect(self.screen, TEAM_COL[owner], r)
            pygame.draw.rect(self.screen, (20, 20, 20), r, 2)
        if tw.top is not None:
            r = pygame.Rect(0, 0, 190 * S, 190 * S)
            r.center = (cx, cy)
            pygame.draw.rect(self.screen, TEAM_COL[tw.top], r)
            pygame.draw.rect(self.screen, (255, 255, 255), r, 2)
        # 编号写在朝向场地中心的一侧
        dx = math.copysign(34, site.y) if site.y else 0
        dy = 0 if site.y else math.copysign(34, site.x)
        self.text(str(site.id), cx + dx, cy + dy, 14, (60, 60, 60), center=True)

    def _item(self, kind, team, x, y):
        if kind == BLOCK:
            r = pygame.Rect(x - 8, y - 8, 16, 16)
            pygame.draw.rect(self.screen, TEAM_COL[team], r)
            pygame.draw.rect(self.screen, (20, 20, 20), r, 2)
        elif kind == TOP:
            self.screen.fill(TEAM_COL[RED], (x - 6, y - 6, 6, 12))
            self.screen.fill(TEAM_COL[BLUE], (x, y - 6, 6, 12))
            pygame.draw.rect(self.screen, (255, 255, 255), (x - 6, y - 6, 12, 12), 1)
        else:
            pygame.draw.circle(self.screen, GOLD, (x, y), 9)
            pygame.draw.circle(self.screen, (90, 60, 0), (x, y), 9, 2)

    def _robot(self, r, a):
        px, py = self.prev[r.team]
        cx, cy = w2s(px + (r.x - px) * a, py + (r.y - py) * a)
        rad = self.cfg.robot_radius * S
        pygame.draw.circle(self.screen, TEAM_LIGHT[r.team], (cx, cy), rad)
        pygame.draw.circle(self.screen, TEAM_COL[r.team], (cx, cy), rad, 4)
        held = r.items + (["stone"] if r.stone else [])
        for i, kind in enumerate(held):
            self._item(kind, r.team, cx + (i - (len(held) - 1) / 2) * 20, cy)
        if r.action is not None and r.total > 0:
            frac = 1 - max(r.left, 0) / r.total
            box = pygame.Rect(cx - rad - 6, cy - rad - 6, 2 * rad + 12, 2 * rad + 12)
            pygame.draw.arc(self.screen, (255, 230, 90), box, math.pi / 2 - frac * 2 * math.pi,
                            math.pi / 2, 5)
            self.text(label(r.action), cx, cy + rad + 14, 14, (255, 230, 90), center=True)
        self.text(self.names[r.team], cx, cy - rad - 14, 14, INK, center=True)

    @staticmethod
    def _intent(c):
        """"高层动作名  注视 注视目标名"，没有动作时为"等待"。"""
        p = c.pilot  # 第一个 tick 之前 Agent 还没有 Seat
        if p is None or p.macro is None:
            return "等待"
        return f"{macro_name(p.macro)}  注视 {gaze_name(p.gaze)}"

    def _target(self, c):
        """画出 AI 当前高层动作的目标，返回"高层动作名  注视 注视目标名"。"""
        intent = self._intent(c)
        p = c.pilot
        if p is None or p.macro is None:
            return intent
        m = p.macro
        a = primitive(m)
        if a is None or a[0] == "discard":  # 等待、原地丢弃没有目标点
            return intent
        r = self.sim.robots[c.team]
        p = (PEDESTAL if a[0] == "stone" else TRANSFER[c.team] if a[0] in ("pick", "pick_stone", "return")
             else (SITES[a[1]].x, SITES[a[1]].y))
        pygame.draw.line(self.screen, TEAM_COL[c.team], w2s(r.x, r.y), w2s(*p), 2)
        pygame.draw.circle(self.screen, TEAM_COL[c.team], w2s(*p), 8, 2)
        return intent

    def _panel(self, intents):
        sim, x, y = self.sim, PANEL_X, 20
        scores = sim.scores()
        for t in (RED, BLUE):
            self.text(f"{TEAM_NAME[t]}（{self.names[t]}）", x, y, 22, TEAM_COL[t] if t == RED else (120, 150, 255))
            r = sim.robots[t]
            if sim.pedestal == t:
                stone = "已安放 +250"
            elif sim.pedestal is not None:
                stone = "对方已安放"
            elif r.stone:
                stone = "BR 持有"
            elif sim.stone_ready[t]:
                stone = "在传递区等待交接"
            elif sim.stone_eta[t] is not None:
                stone = f"TR 运送中 {sim.stone_eta[t] - sim.t:.0f}s"
            else:
                stone = "—"
            nxt = sim.next_delivery[t] - sim.t
            lo, hi = min(sim.perf[t].values()), max(sim.perf[t].values())
            perf = "" if lo == hi == 1 else f"    性能 x{lo:g}" if lo == hi else f"    性能 x{lo:.2f}~{hi:.2f}"
            rows = [f"得分 {scores[t]}    全塔 {len(sim.full_towers(t))}" + perf,
                    f"保护法则：{'已解锁' if sim.unlocked[t] else '未解锁'}    五色石：{stone}",
                    f"传递区：地块×{sim.transfer[t][BLOCK]}  天空块×{sim.transfer[t][TOP]}"
                    + (f"    下批 {max(nxt, 0):.0f}s" if nxt < 1e6 else "    已送完")]
            if t in intents:
                rows.append(f"AI 意图：{intents[t]}")
            for i, row in enumerate(rows):
                self.text(row, x, y + 30 + i * 22, 17)
            y += 30 + len(rows) * 22 + 14

        humans = [c for c in self.ctrl if isinstance(c, Human)]
        if humans:
            self.text("当前可用操作", x, y, 17, DIM)
            opts = options(sim, humans[0].team)
            for i, (k, a) in enumerate(opts.items()):
                self.text(f"[{KEY_NAME[k]}] {label(a)}", x + 8, y + 24 + i * 22, 17, (255, 230, 90))
            y += 24 + 4 * 22 + 8
        self.text("最近事件", x, y, 17, DIM)
        for i, (t, team, a, ok) in enumerate(sim.events[-7:]):
            self.text(f"{t:5.1f}s  {TEAM_NAME[team]}  {label(a)}" + ("" if ok else "  ✗失败"),
                      x + 8, y + 24 + i * 20, 14, TEAM_LIGHT[team] if ok else DIM)
        self.text("WASD 移动  E 交互  R 拿天空块  F 翻转  空格 上下L2", x, H - 72, 14, DIM)
        self.text("P 暂停  回车 重开  Esc 退出", x, H - 50, 14, DIM)
        self.text("两座全塔且至少一座在公共区 → 解锁五色石（250 分）", x, H - 28, 14, DIM)

    @staticmethod
    def _panel_position(i, n):
        """n 个面板窗口中的第 i 个：依次排在主窗口右侧，放不下时整体靠屏幕右边（可能盖住主窗口）。"""
        try:
            x, y = video.Window.from_display_module().position
            screen_w = pygame.display.get_desktop_sizes()[0][0]
        except (pygame.error, IndexError):
            return None
        left = max(min(x + W, screen_w - n * PANEL_W), 0)
        return left + i * PANEL_W, y

    def panel_lines(self, team):
        """team 感知面板的文字（测试用）。"""
        seat = self.ctrl[team].seat
        if team not in self.panels or seat is None:
            return []
        return [s for s, _ in self.panels[team].panel.rows(self.sim, seat, team, self._intent(self.ctrl[team]))]

    def close_panel(self, window):
        """关掉某个面板窗口；不是面板窗口返回 False。"""
        for t, p in list(self.panels.items()):
            if p.owns(window):
                p.close()
                del self.panels[t]
                return True
        return False

    def _perception_overlay(self, t, seat):
        """场地上画网络方 t 的相机视场扇形和 WorldModel 对对手位置的估计。"""
        sim = self.sim
        r = sim.robots[t]
        bearing, half, reach = sim.camera_bearing(t), sim.rig.fov_h / 2, 3000.0
        pts = [w2s(r.x, r.y)] + [w2s(r.x + reach * math.cos(bearing + a), r.y + reach * math.sin(bearing + a))
                                 for a in (-half + k * half / 4 for k in range(9))]
        layer = pygame.Surface((W, H), pygame.SRCALPHA)
        pygame.draw.polygon(layer, (*TEAM_LIGHT[t], 60), pts)
        self.screen.blit(layer, (0, 0))
        o = seat.ws.opponent
        if o.x is not None:
            std = math.sqrt(max(o.pos_cov.trace() / 2, 0.0)) if o.pos_cov is not None else 0.0
            pygame.draw.circle(self.screen, TEAM_LIGHT[t], w2s(o.x, o.y), max(int(max(std, 150) * S), 4), 2)

    def draw(self):
        sim, scr = self.sim, self.screen
        scr.fill(BG)
        scr.blit(self.field, (0, 0))
        scores = sim.scores()
        left = max(self.cfg.match_time - sim.t, 0)
        mid = OX + VX * S
        self.text(f"{int(left) // 60}:{int(left) % 60:02d}", mid, 46, 40, center=True)
        self.text(str(scores[RED]), mid - 170, 46, 40, TEAM_COL[RED], center=True)
        self.text(str(scores[BLUE]), mid + 170, 46, 40, (120, 150, 255), center=True)

        for site, tw in zip(SITES, sim.towers):
            self._tower(site, tw)
        px, py = w2s(*PEDESTAL)
        pygame.draw.circle(scr, (100, 62, 0), (px, py), PEDESTAL_R * S)
        if sim.pedestal is not None:
            self._item("stone", sim.pedestal, px, py)
            pygame.draw.circle(scr, TEAM_COL[sim.pedestal], (px, py), 13, 3)
        for t in (RED, BLUE):
            m = team_side(t)
            stock = ([BLOCK] * sim.transfer[t][BLOCK] + [TOP] * sim.transfer[t][TOP]
                     + (["stone"] if sim.stone_ready[t] else []))
            for i, kind in enumerate(stock):
                x, y = w2s(-1050 - (i // 3) * 260, m * 3500 - (i % 3 - 1) * 280)
                self._item(kind, t, x, y)
        intents = {c.team: self._target(c) for c in self.ctrl if isinstance(c, Agent)}
        a = min(self.acc / self.cfg.dt, 1.0)
        for t in self.panels:
            if self.ctrl[t].seat is not None:
                self._perception_overlay(t, self.ctrl[t].seat)
        for r in sim.robots:
            self._robot(r, a)
        self._panel(intents)
        for t, p in self.panels.items():
            p.show(sim, self.ctrl[t].seat, self.names[t], self._intent(self.ctrl[t]))

        if sim.done or self.paused:
            shade = pygame.Surface((int(2 * VX * S), 120), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 190))
            scr.blit(shade, (OX, OY + VY * S - 60))
            if sim.done:
                msg = ("平局" if scores[RED] == scores[BLUE]
                       else f"{TEAM_NAME[scores[BLUE] > scores[RED]]}获胜")
                msg = f"{msg}  {scores[RED]} : {scores[BLUE]}"
            else:
                msg = "已暂停"
            self.text(msg, mid, OY + VY * S - 12, 40, center=True)
            self.text("回车 重新开始" if sim.done else "P 继续", mid, OY + VY * S + 34, 17, DIM, center=True)

    def run(self):
        clock = pygame.time.Clock()
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.WINDOWCLOSE and self.close_panel(getattr(ev, "window", None)):
                    continue   # 关掉面板窗口不退出
                if ev.type in (pygame.QUIT, pygame.WINDOWCLOSE) or (
                        ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(ev)
            self.update(clock.tick(60) / 1000)
            self.draw()
            pygame.display.flip()
