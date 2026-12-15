"""决策层的对局循环：每队一个 Seat（代理前端 + 本机定位 + 车体自信息 + WorldModel + Pilot），策略随时可以重新决策。

策略协议：
- WorldState 策略：policy(ws) -> Decision（已是真实编号，蓝方镜像由策略自己换算）。
- 真值策略（规则基线）：带属性 uses_truth = True，policy(sim, team) -> 高层动作编号，
  包装为 Decision(m, GAZE_AUTO)。
"""
import math

from common.config import Config
from common.field import BLUE, RED, START, team_side
from sense.localizer import Localizer
from strategy.world_model import WorldModel
from strategy.actions import GAZE_AUTO, Decision
from strategy.mask import premise_failed

from ..frontends.self_info import SelfInfoSource
from ..frontends.surrogate import SurrogateFrontend
from .pilot import Pilot, truth_valid
from .sim import Sim


class Seat:
    """一队的感知、判断与执行：每个 tick 由仿真生成检测帧与 SelfInfo；视觉部分（前端 + Localizer）
    给出检测与本机位姿，决策部分的 WorldModel 整理成 WorldState，Pilot 按 WorldState 执行。"""

    def __init__(self, team, cfg, rig, seed=None):
        self.team, self.cfg = team, cfg
        self.pilot = Pilot(team, seed)
        self.frontend = SurrogateFrontend(rig)
        self.self_info = SelfInfoSource()
        yaw = math.atan2(-team_side(team), 0.0)  # 开局面向场地中线
        start = (*START[team], yaw)
        self.localizer = Localizer(start)
        self.world = WorldModel(team, cfg, start, opponent_start=START[1 - team])
        self._snapshot = None
        self.control = self.world.control_view()
        self.last_decision = -math.inf
        self.forecast = None
        self.last_frames = []    # 本 tick 前端给出的检测帧（界面显示用）
        self.uses_truth = False  # 真值策略：只在动作结束或真值前提失效时重新决策
        self.light = False       # 只跟踪对手位置，不维护完整 WorldState（见 drive_by_truth）

    def drive_by_truth(self, truth, light):
        """truth：由真值策略驱动。light：真值策略用不到 WorldState，只保留 Pilot 避让所需的对手跟踪，速度更快。

        完整感知还会在对手跟丢后，按新出现的塔块推断其位置。light 没有这条线索，避让路线偶尔不同，
        约 1% 的对局会因此走向不同。
        """
        self.uses_truth = bool(truth)
        self.light = self.uses_truth and light

    @property
    def ws(self):
        """决策和界面按需获取快照，历史状态不会随仿真改变。"""
        if self.light:
            raise RuntimeError("light 模式的规则基线不维护 WorldState，需要查看时请用 light=False")
        if self._snapshot is None:
            self._snapshot = self.world.state()
        return self._snapshot

    @ws.setter
    def ws(self, snapshot):
        self._snapshot = self.control = snapshot

    def sense(self, sim):
        self.advance(sim)
        return self.ws

    def advance(self, sim):
        """本 tick 的检测帧先于 SelfInfo 处理。"""
        self.last_frames = self.frontend.observe(sim, self.team, movers_only=self.light)
        if self.light:
            for frame in self.last_frames:
                self.world.track(frame)
            self.control = self.world.control_view()
            return
        for frame in self.last_frames:
            self.localizer.observe(frame.localization)
            self.world.update(frame)
        self._update_self(sim)

    def _update_self(self, sim):
        st = self.pilot.status
        info = self.self_info.make(sim, self.team, st.current, st.last, self.pilot.gaze)
        self.localizer.odometry(info.odometry)
        self.world.update_pose(self.localizer.estimate(info.t))
        self.world.update_self(info)
        self._snapshot = None
        self.control = self.world.control_view()

    def needs_decision(self, sim, ws):
        """需要重新决策的原因："ended" / "premise" / "period"，不需要则 None。

        机器人正在执行原子动作（或原子动作刚结束、Pilot 还没读到结果）时一律返回 None，
        所以中断不会发生在原子动作中途。前提失效时先 pilot.abort，并把中断状态同步进 WorldState。
        真值策略只看动作结束与真值前提，不做周期决策：否则 WorldState 还没确认的真值选择会反复中断重来。
        """
        p = self.pilot
        if sim.robots[self.team].action is not None:
            return None
        if p.idle:
            return "ended"
        if p.fired:
            return None
        if self.uses_truth:
            failed = not truth_valid(sim, self.team, p.macro)
        else:
            failed = premise_failed(ws, p.macro, self.cfg)
        if failed:
            p.abort(sim)
            if not self.light:
                self._update_self(sim)
            return "premise"
        if not self.uses_truth and sim.t - self.last_decision >= self.cfg.decision_period - 1e-9:
            return "period"
        return None

    def assign(self, sim, decision):
        self.pilot.set(sim, decision)
        self.last_decision = sim.t


class Match:
    """对局循环：pending() 列出需要决策的队伍，assign() 下达 Decision，run() 推进到下一次需要决策。

    truth[team] 为 True 表示该队由真值策略（规则基线）驱动，调用方自行调用 policy(sim, team)。
    light 为 True 时这些队伍只跟踪对手，不能读取其 WorldState（见 Seat.drive_by_truth）。
    """

    def __init__(self, cfg=None, seed=None, perf=(1.0, 1.0), rig=None, truth=(False, False), light=False):
        self.sim = Sim(cfg or Config(), seed, perf, rig)
        self.seats = [Seat(t, self.sim.cfg, self.sim.rig, None if seed is None else seed * 2 + t)
                      for t in (RED, BLUE)]
        for seat in self.seats:
            seat.drive_by_truth(truth[seat.team], light)
            seat.advance(self.sim)
        self._tick, self._todo = None, set()

    def pending(self):
        """需要做决策的队伍（每个 tick 只判定一次，前提失效时的中断在这里发生）。"""
        sim = self.sim
        if sim.done:
            return []
        if self._tick != sim.tick:
            self._tick = sim.tick
            self._todo = {t for t, seat in enumerate(self.seats) if seat.needs_decision(sim, seat.control)}
        return sorted(self._todo)

    def world_state(self, team):
        """最近一次感知（或中断后刷新）的 WorldState，按需生成，不共享跨 tick 的可变对象。"""
        return self.seats[team].ws

    def assign(self, team, decision):
        self.seats[team].assign(self.sim, decision)
        self._todo.discard(team)

    def run(self):
        """推进到有队伍需要决策或比赛结束。每 tick：各队 pilot.command -> sim.step -> 各队感知。"""
        sim = self.sim
        while not sim.done and not self.pending():
            sim.step({s.team: s.pilot.command(sim, s.control) for s in self.seats})
            for seat in self.seats:
                seat.advance(sim)


class Agent:
    """策略 + Seat：每个 tick 给出一台 BR 的 Command，内部完成感知。"""

    def __init__(self, team, policy, seed=None, rig=None, light=False):
        self.team, self.policy, self.seed, self.rig, self.light = team, policy, seed, rig, light
        self.seat, self.sim, self.tick = None, None, None
        self.next = None

    @property
    def pilot(self):
        return None if self.seat is None else self.seat.pilot

    def _sync(self, sim):
        """换了一局就新建 Seat；每个 tick 感知一次。"""
        if sim is not self.sim:
            self.sim, self.tick = sim, None
            self.seat = Seat(self.team, sim.cfg, self.rig or sim.rig, self.seed)
            self.seat.drive_by_truth(getattr(self.policy, "uses_truth", False), self.light)
        if self.tick != sim.tick:
            self.tick = sim.tick
            self.seat.advance(sim)
        return self.seat

    def decide(self, sim):
        """需要决策时先选好下一个 Decision，但不下达。

        每个 tick 先对所有 Agent 调 decide()，再调 command()：同一 tick 决策的双方
        互相看不到对方刚选的动作。
        """
        seat = self._sync(sim)
        if seat.needs_decision(sim, seat.control):
            self.next = (Decision(self.policy(sim, self.team), GAZE_AUTO) if seat.uses_truth
                         else self.policy(seat.ws))
            seat.forecast = getattr(self.policy, "forecast", {}).get(self.team)

    def command(self, sim):
        seat = self._sync(sim)
        if self.next is not None:
            seat.assign(sim, self.next)
            self.next = None
        return seat.pilot.command(sim, seat.control)


def play(policies, cfg=None, seed=None, perf=(1.0, 1.0), rig=None, light=False):
    """policies: [红方策略, 蓝方策略]，协议见模块说明。

    perf 为两队的性能系数，各为一个数或 {参数名: 系数}（见 config.perf_factors）。返回终局 Sim。
    light 为 True 时规则基线只跟踪对手，批量对战更快（见 Seat.drive_by_truth）。
    """
    sim = Sim(cfg or Config(), seed, perf, rig)
    agents = [Agent(t, policies[t], None if seed is None else seed * 2 + t, light=light) for t in (RED, BLUE)]
    while not sim.done:
        for a in agents:
            a.decide(sim)
        sim.step({a.team: a.command(sim) for a in agents})
    return sim
