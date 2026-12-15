"""启动对战界面。

    python play.py                      人工（红）对 规则基线 l2
    python play.py --blue flipper       换一个对手
    python play.py --red home --blue l2 --speed 4    观战
    python play.py --blue runs/demo/best.pt          对战训练好的神经网络
"""
import argparse

from simulation.arena.baselines import HELP, is_baseline, make
from simulation.ui import Game


def player(name):
    if name == "human":
        return "human"
    if is_baseline(name):
        return (name, make(name))
    from strategy.model import load_policy
    return ("神经网络", load_policy(name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    who = f"human、{HELP} 或模型文件路径"
    ap.add_argument("--red", default="human", help=who)
    ap.add_argument("--blue", default="l2", help=who)
    ap.add_argument("--red-perf", type=float, default=1.0, help="红方 BR 性能系数（所有参数同一个：移动速度乘、动作耗时除）")
    ap.add_argument("--blue-perf", type=float, default=1.0, help="蓝方 BR 性能系数")
    ap.add_argument("--speed", type=float, default=1.0, help="仿真倍速")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    Game(player(args.red), player(args.blue), seed=args.seed, speed=args.speed,
         perf=(args.red_perf, args.blue_perf)).run()
