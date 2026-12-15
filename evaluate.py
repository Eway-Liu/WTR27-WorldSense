"""批量对战统计。--games 为每个对手的局数，按相同种子配对换边。

    python evaluate.py runs/demo/best.pt
    python evaluate.py l2 --games 200
    python evaluate.py runs/demo/best.pt --opponents new --games 10 --csv stages.csv
    python evaluate.py runs/demo/best.pt --opponents planner 05-strict-builder --opp-perf 1.3
"""
import argparse
import csv
import math
from contextlib import nullcontext

from common.config import EVAL_JITTER, eval_perf
from common.field import SITES
from simulation.arena.baselines import (COMBINATIONS, HELP, HOLDOUT, LEGACY, NAMES, TRAINING, is_baseline,
                                        make)
from simulation.arena.match import play
from simulation.metrics import game_metrics, summarize
from simulation.process import use_full_speed


def kind(i):
    s = SITES[i]
    return "own" if s.owner is not None else "l1pub" if s.level == 1 else "l2"


def matchup(model, opponent, args):
    games = []
    for i in range(args.games):
        side, pair = i % 2, args.seed + i // 2
        pols = [None, None]
        pols[side] = model if model is not None else make(args.player, pair)
        pols[1 - side] = make(opponent, pair)
        sim = play(pols, seed=pair, perf=eval_perf(pair, side, args.opp_perf, args.jitter), light=True)
        scores = sim.scores()
        stats = game_metrics(sim, side)
        full = [kind(t) for t in sim.full_towers(side)]
        stats.update(score=scores[side], opponent_score=scores[1 - side],
                     own=full.count("own"), l1pub=full.count("l1pub"), l2=full.count("l2"),
                     flips=sum(t == side and a[0] == "flip" and ok for _, t, a, ok in sim.events))
        games.append(stats)
    return summarize(games)


def display(row):
    def fmt(key, spec=".1f"):
        return "—" if row[key] is None else format(row[key], spec)

    n = row["games"]
    w, d = round(row["win_rate"] * n), round(row["draw_rate"] * n)
    print(f"{row['opponent']:<26} | {w}/{d}/{n - w - d} {fmt('win_rate', '.1%')} | "
          f"{row['score']:.0f}:{row['opponent_score']:.0f} {row['final_diff']:+.1f} | "
          f"{fmt('unlock_s')}/{fmt('pick_s')}/{fmt('place_s')} | {fmt('stone_rate', '.1%')} | "
          f"{fmt('stone_diff')}/{fmt('post_net')} | "
          f"{fmt('win_after_stone', '.1%')}({row['claimed']})/{fmt('comeback', '.1%')}({row['lost']}) | "
          f"{fmt('last30_net')} | {row['own']:.1f}/{row['l1pub']:.1f}/{row['l2']:.1f} | {row['flips']:.1f}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("player", help=f"模型文件路径，或 {HELP}")
    ap.add_argument("--opponents", nargs="+", default=["legacy"],
                    help="legacy（默认）、new、all、\ntraining（训练池）、holdout（留出组）或指定基线名")
    ap.add_argument("--games", type=int, default=100, help="对每个基线打的局数（红蓝交替）")
    ap.add_argument("--opp-perf", type=float, default=1.0, help="对手 BR 性能系数")
    ap.add_argument("--jitter", type=float, default=EVAL_JITTER, help="双方各性能参数的随机扰动幅度，0 为固定性能")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", help="另存每种对手的汇总结果")
    args = ap.parse_args()
    use_full_speed()
    if args.games <= 0 or not math.isfinite(args.opp_perf) or args.opp_perf <= 0:
        ap.error("局数与性能系数必须为正数")
    if not 0 <= args.jitter < 1:
        ap.error("扰动幅度必须在 [0, 1) 内")
    groups = {"legacy": LEGACY, "new": COMBINATIONS, "all": NAMES, "training": TRAINING, "holdout": HOLDOUT}
    opponents = dict.fromkeys(n for key in args.opponents for n in groups.get(key, (key,)))
    model = None
    try:
        for name in opponents:
            make(name)
        if is_baseline(args.player):
            make(args.player)
        else:
            from strategy.model import load_policy
            model = load_policy(args.player)
    except ValueError as exc:
        ap.error(str(exc))

    print(f"{args.player}，每个对手 {args.games} 局，对手性能 x{args.opp_perf}，扰动 ±{args.jitter:.0%}")
    print("对手 | 胜/待裁判/负 胜率 | 均分:对手均分 分差 | 解锁/接取/安放(s) | 抢石率 | "
          "安放时分差/安放后净分 | 抢石后胜率(局)/失石后胜率(局) | 末30秒净分 | 全塔(专属/L1公共/L2) | 翻转")
    try:
        output = open(args.csv, "x", newline="", encoding="utf-8") if args.csv else nullcontext()
    except OSError as exc:
        ap.error(str(exc))
    with output as f:
        writer = None
        for name in opponents:
            row = dict(player=args.player, opponent=name, perf=args.opp_perf, jitter=args.jitter, seed=args.seed,
                       **matchup(model, name, args))
            display(row)
            if f is not None:
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
