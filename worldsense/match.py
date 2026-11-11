"""决策层的对局循环：策略在上一个高层动作结束时做下一次决策。"""
from .config import Config
from .field import BLUE, RED
from .pilot import Pilot
from .sim import Sim


class Match:
    def __init__(self, cfg=None, seed=None):
        self.sim = Sim(cfg or Config(), seed)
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


def play(policies, cfg=None, seed=None):
    """policies: [红方策略, 蓝方策略]，各为 f(sim, team) -> 高层动作。返回终局 Sim。"""
    m = Match(cfg, seed)
    while not m.sim.done:
        for t in m.pending():
            m.assign(t, policies[t](m.sim, t))
        m.run()
    return m.sim
