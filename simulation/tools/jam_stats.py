"""统计对局中两台机器人互相卡位的时长。

    python -m simulation.tools.jam_stats --red planner --blue planner --games 6
    python -m simulation.tools.jam_stats --red planner --blue runs/worldstate/best.pt

卡位：两车同层、中心距 < 2×半径 + 150 mm、都不在执行原子动作，且 2 s 内各自移动 < 50 mm；
满足条件的连续时长算一段。
"""
import argparse
import math

from common.config import Config
from simulation.arena.baselines import HELP, is_baseline, make
from simulation.arena.match import Agent
from simulation.arena.sim import Sim

GAP = 150.0      # mm
WINDOW = 2.0     # s
STILL = 50.0     # mm


def policy(name):
    if is_baseline(name):
        return make(name)
    from strategy.model import load_policy
    return load_policy(name)


def jams(red, blue, seed):
    """一局的卡位段 [(开始时刻, 时长)]。red / blue 为策略。"""
    sim = Sim(Config(), seed)
    agents = [Agent(t, p, seed * 2 + t) for t, p in enumerate((red, blue))]
    k = round(WINDOW / sim.cfg.dt)
    hist, out, run = [], [], 0.0
    while not sim.done:
        for a in agents:
            a.decide(sim)
        sim.step({a.team: a.command(sim) for a in agents})
        R, B = sim.robots
        hist.append(((R.x, R.y), (B.x, B.y)))
        still = len(hist) > k and all(math.dist(hist[-1][i], hist[-1 - k][i]) < STILL for i in (0, 1))
        jammed = (still and R.level == B.level and R.action is None and B.action is None
                  and math.hypot(R.x - B.x, R.y - B.y) < 2 * sim.cfg.robot_radius + GAP)
        if jammed:
            run += sim.cfg.dt
        elif run:
            out.append((sim.t - run, run))
            run = 0.0
    if run:
        out.append((sim.t - run, run))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--red", default="planner", help=f"模型文件路径，或 {HELP}")
    ap.add_argument("--blue", default="planner")
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    total, longest = 0.0, 0.0
    for g in range(args.games):
        segs = jams(policy(args.red), policy(args.blue), args.seed + g)
        total += sum(d for _, d in segs)
        longest = max([longest] + [d for _, d in segs])
        for t0, d in segs:
            if d >= 5:
                print(f"第 {g} 局  {t0:6.1f}s 起  卡位 {d:.1f}s")
    print(f"{args.games} 局累计卡位 {total:.1f}s，最长一段 {longest:.1f}s")
