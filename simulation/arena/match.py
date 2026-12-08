"""决策层的对局循环：策略在上一个高层动作结束时做下一次决策。"""
from common.config import Config
from common.field import BLUE, RED

from .pilot import Pilot
from .sim import Sim


class Match:
    def __init__(self, cfg=None, seed=None, perf=(1.0, 1.0)):
        self.sim = Sim(cfg or Config(), seed, perf)
        self.pilots = [Pilot(t, None if seed is None else seed * 2 + t) for t in (RED, BLUE)]

    def pending(self):
        """需要做决策的队伍。"""
        if self.sim.done:
            return []
        return [t for t in (RED, BLUE)
                if self.pilots[t].idle and self.sim.robots[t].action is None]

    def assign(self, team, macro):
        self.pilots[team].set(self.sim, macro)

    def run(self):
        """推进到有队伍需要决策或比赛结束。"""
        sim = self.sim
        while not sim.done and not self.pending():
            sim.step({t: self.pilots[t].command(sim) for t in (RED, BLUE)})


class Agent:
    """策略 + 执行器：每个 tick 给出一台 BR 的 Command。"""

    def __init__(self, team, policy, seed=None):
        self.team, self.policy = team, policy
        self.pilot = Pilot(team, seed)
        self.next = None

    def decide(self, sim):
        """需要决策时先选好下一个高层动作，但不下达。

        每个 tick 先对所有 Agent 调 decide()，再调 command()：同一 tick 决策的双方
        互相看不到对方刚选的动作。
        """
        if self.pilot.idle and sim.robots[self.team].action is None:
            self.next = self.policy(sim, self.team)

    def command(self, sim):
        if self.next is not None:
            self.pilot.set(sim, self.next)
            self.next = None
        return self.pilot.command(sim)


def play(policies, cfg=None, seed=None, perf=(1.0, 1.0)):
    """policies: [红方策略, 蓝方策略]，各为 f(sim, team) -> 高层动作。

    perf 为两队的性能系数，各为一个数或 {参数名: 系数}（见 config.perf_factors）。返回终局 Sim。
    """
    sim = Sim(cfg or Config(), seed, perf)
    agents = [Agent(t, policies[t], None if seed is None else seed * 2 + t) for t in (RED, BLUE)]
    while not sim.done:
        for a in agents:
            a.decide(sim)
        sim.step({a.team: a.command(sim) for a in agents})
    return sim
