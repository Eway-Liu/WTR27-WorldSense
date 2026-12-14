"""批量对战统计：模型（或规则基线）对各规则基线的胜率、比分和建塔位置分布。

    python evaluate.py runs/demo/best.pt
    python evaluate.py l2 --games 200
    python evaluate.py runs/demo/best.pt --opp-perf 1.3    对手 BR 快 30%
"""
import argparse

from simulation.arena.baselines import NAMES, make
from common.field import SITES
from simulation.arena.match import play


def kind(i):
    s = SITES[i]
    return "own" if s.owner is not None else "l1pub" if s.level == 1 else "l2"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("player", help=f"模型文件路径，或 {'、'.join(NAMES)}")
    ap.add_argument("--games", type=int, default=100, help="对每个基线打的局数（红蓝各半）")
    ap.add_argument("--opp-perf", type=float, default=1.0, help="对手 BR 的性能系数（所有参数同一个：移动速度乘、动作耗时除）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.player in NAMES:
        policy = make(args.player, args.seed)
    else:
        from strategy.model import load_policy
        policy = load_policy(args.player)

    print(f"{args.player}，每个对手 {args.games} 局，对手性能 x{args.opp_perf}")
    print("列：对手 | 胜/待裁判/负 | 均分:对手均分 | 五色石安放率 | 场均全塔（专属/L1公共/L2） | 场均翻转")
    for name in NAMES:
        w = d = stone = flips = pts = opp = 0
        full = {"own": 0, "l1pub": 0, "l2": 0}
        for i in range(args.games):
            side = i % 2
            pols = [None, None]
            pols[side], pols[1 - side] = policy, make(name, args.seed + i)
            perf = [1.0, 1.0]
            perf[1 - side] = args.opp_perf
            sim = play(pols, seed=args.seed + i, perf=perf)
            s = sim.scores()
            winner = sim.winner()
            w, d = w + (winner == side), d + (winner is None)
            pts, opp = pts + s[side], opp + s[1 - side]
            stone += sim.pedestal == side
            flips += sum(1 for e in sim.events if e[1] == side and e[2][0] == "flip" and e[3])
            for t in sim.full_towers(side):
                full[kind(t)] += 1
        n = args.games
        print(f"{name:<8} | {w}/{d}/{n - w - d} | {pts / n:.0f}:{opp / n:.0f} | {stone / n:.0%} | "
              f"{full['own'] / n:.1f}/{full['l1pub'] / n:.1f}/{full['l2'] / n:.1f} | {flips / n:.1f}")
