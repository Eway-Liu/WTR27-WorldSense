"""训练评估和独立对战共用的分阶段指标，均按被评估方视角。"""
from statistics import fmean


def game_metrics(sim, side):
    def margin(scores):
        return scores[side] - scores[1 - side]

    def finished(kind):
        return next((t for t, team, a, ok in sim.events if ok and team == side and a[0] == kind), None)

    diff = margin(sim.scores())
    claimed = sim.pedestal == side
    lost = sim.pedestal == 1 - side
    at_stone = margin(sim.stone_scores) if sim.stone_scores is not None else None
    winner = sim.winner()
    win = winner == side
    return dict(unlock_s=sim.unlock_times[side], pick_s=finished("pick_stone"), place_s=finished("stone"),
                stone_rate=claimed, stone_diff=at_stone,
                post_net=diff - at_stone if at_stone is not None else None,
                win_after_stone=win if claimed else None, comeback=win if lost else None,
                last30_net=diff - margin(sim.closing_scores), final_diff=diff,
                win_rate=win, draw_rate=winner is None)


def summarize(games):
    """缺失值不计入均值，两种条件胜率分别使用本方和对方安放的局数。"""
    summary = dict(games=len(games),
                   claimed=sum(g["win_after_stone"] is not None for g in games),
                   lost=sum(g["comeback"] is not None for g in games))
    for key in games[0]:
        values = [g[key] for g in games if g[key] is not None]
        summary[key] = fmean(values) if values else None
    return summary
