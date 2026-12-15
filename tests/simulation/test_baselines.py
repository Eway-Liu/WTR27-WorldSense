from types import SimpleNamespace

import pytest

import evaluate
from common.config import PERF_KEYS, eval_perf
from common.field import BLUE, RED
from common.rules import BLOCK, TOP
from simulation.arena.baselines import (COMBINATIONS, HOLDOUT, LEGACY, NAMES, TRAINING, Baseline, make,
                                        rotating_opponents)
from simulation.arena.match import play
from simulation.arena.pilot import truth_valid
from simulation.arena.sim import Sim, Tower
from simulation.arena.tactics import POSTS
from simulation.metrics import game_metrics, summarize
from strategy.actions import (FLIP_TOP, PICK_BLOCK, PICK_STONE, PICK_TOP, PLACE_BLOCK,
                              PLACE_STONE, PLACE_TOP, RETURN_BLOCK, WAIT)


def test_pool_and_rotation():
    assert len(set(COMBINATIONS)) == 63
    assert len(NAMES) == len(LEGACY) + 63
    assert "20-strict-adaptive" not in NAMES
    assert {n for i in range(7) for n in rotating_opponents(i)} == set(COMBINATIONS)
    for i in range(7):
        assert len({n.rsplit("-", 1)[0] for n in rotating_opponents(i)}) == 9
    assert make("50-strict-builder").opening == (5, 0)
    for name in ("unknown", "01-strict-planner", "05-fast-planner", "05-strict-invalid",
                 "55-strict-flipper", "08-opportunistic-denier"):
        with pytest.raises(ValueError):
            make(name)


def test_training_pool_excludes_holdout():
    assert len(TRAINING) == len(set(TRAINING)) == 14 and set(TRAINING) <= set(NAMES)
    assert len(HOLDOUT) == 14 and not set(HOLDOUT) & set(TRAINING)
    for i in range(7):  # 每次轮换评估都有留出对手
        assert set(rotating_opponents(i)) & set(HOLDOUT)


def test_eval_perf_is_paired_and_scaled():
    a, b = eval_perf(3, 0, 1.6), eval_perf(3, 1, 1.6)
    assert a != eval_perf(4, 0, 1.6)
    for k in PERF_KEYS:  # 扰动跟随场地一侧，换边后只有对手系数换位
        assert .9 <= a[0][k] <= 1.1 and .9 <= b[1][k] <= 1.1
        assert a[1][k] == pytest.approx(1.6 * b[1][k]) and b[0][k] == pytest.approx(1.6 * a[0][k])
    assert eval_perf(3, 0, 1.6, 0) == [dict.fromkeys(PERF_KEYS, 1.0), dict.fromkeys(PERF_KEYS, 1.6)]


@pytest.mark.parametrize("team,first", [(RED, 0), (BLUE, 9)])
def test_opening_mirror_interruption_and_stone(team, first):
    sim = Sim()
    strict = make("05-strict-builder")
    opportunistic = make("05-opportunistic-builder")
    r = sim.robots[team]
    r.items = [BLOCK]
    assert strict(sim, team) == PLACE_BLOCK + first
    sim.towers[first] = Tower([team, team], team)
    sim.towers[4] = Tower([1 - team, 1 - team], 1 - team)
    assert strict(sim, team) == PLACE_BLOCK + 5
    assert opportunistic(sim, team) == FLIP_TOP + 4
    sim.towers[5] = Tower([team, team], 1 - team)
    r.items = [BLOCK, BLOCK]
    assert strict(sim, team) == RETURN_BLOCK
    r.items.clear()
    assert strict(sim, team) == FLIP_TOP + 5
    sim._apply(r, ("flip", 5))
    assert sim.unlocked[team]
    assert strict(sim, team) == WAIT
    sim.stone_ready[team] = True
    assert strict(sim, team) == PICK_STONE
    sim._apply(r, ("pick_stone",))
    assert strict(sim, team) == PLACE_STONE
    sim._apply(sim.robots[1 - team], ("stone",))
    sim.transfer[team][BLOCK] = 1
    assert strict(sim, team) == PICK_BLOCK


def test_post_choices_and_search_isolated():
    sim = Sim()
    sim.pedestal = RED
    r, opp = sim.robots
    r.action = opp.action = None
    r.items = [BLOCK]
    sim.towers[5] = Tower([BLUE, BLUE], BLUE)
    sim.towers[2] = Tower([RED])
    assert make("05-strict-builder")(sim, RED) == PLACE_BLOCK + 2
    assert make("05-strict-flipper")(sim, RED) == FLIP_TOP + 5
    assert make("05-strict-adaptive")(sim, RED) == PLACE_BLOCK + 2
    sim.pedestal = BLUE
    assert make("05-strict-adaptive")(sim, RED) == FLIP_TOP + 5
    sim.tick = 1680
    assert make("05-strict-endgame")(sim, RED) == WAIT
    assert make("05-strict-adaptive")(sim, RED) == WAIT
    sim.tick = 1730
    assert make("05-strict-endgame")(sim, RED) == FLIP_TOP + 5
    sim.tick = 900
    sim.towers[5].top = None
    r.items = opp.items = [TOP]
    r.x, r.y = -2550., 600.
    assert make("05-strict-denier")(sim, RED) == PLACE_TOP + 5

    r.items = [BLOCK]
    sim.transfer[RED][TOP] = 1
    sim.towers[5] = Tower()
    before = repr((sim.robots, sim.transfer, sim.towers, sim.unlocked, sim.events))
    assert make("05-strict-lookahead")(sim, RED) in (PLACE_BLOCK + 2, PICK_TOP)
    assert before == repr((sim.robots, sim.transfer, sim.towers, sim.unlocked, sim.events))


@pytest.mark.parametrize("post", POSTS)
def test_post_game_both_sides_and_metrics(post, monkeypatch):
    original = Baseline.__call__

    def checked(self, sim, team):
        m = original(self, sim, team)
        assert truth_valid(sim, team, m)
        return m

    monkeypatch.setattr(Baseline, "__call__", checked)
    sim = play([make("05-strict-" + post), make("02-opportunistic-" + post)], seed=41)
    assert sim.done and sim.pedestal is not None
    a, b = [game_metrics(sim, side) for side in (sim.pedestal, 1 - sim.pedestal)]
    assert a["unlock_s"] < a["pick_s"] < a["place_s"]
    assert b["place_s"] is None
    assert a["stone_diff"] + a["post_net"] == a["final_diff"]
    for k in ("post_net", "last30_net", "stone_diff", "final_diff"):
        assert a[k] == -b[k]


def test_metrics_conditional_denominators_and_cutoffs():
    sim = Sim()
    empty = game_metrics(sim, RED)
    assert empty["stone_diff"] is None and empty["post_net"] is None
    assert summarize([empty])["comeback"] is None
    sim._apply(sim.robots[BLUE], ("stone",))
    # 同 tick 稍后的得分属于安放后。最后 30 秒单独计入 TR 投放与翻塔。
    sim.towers[2] = Tower([RED, RED], BLUE)
    sim.tick = 1500
    sim.next_delivery = [float("inf"), float("inf")]
    sim.step({})
    sim.delivered[RED][BLOCK] += 2
    sim.towers[2].top = RED
    sim.towers[3] = Tower([RED, RED], RED)
    a, b = [game_metrics(sim, team) for team in (RED, BLUE)]
    assert a["stone_diff"] == -250 and a["post_net"] == 290
    assert a["last30_net"] == 10 + 160 + 140
    assert a["comeback"] and not b["win_after_stone"]
    row = summarize([empty, a, b])
    assert row["claimed"] == row["lost"] == 1
    assert row["comeback"] == 1 and row["win_after_stone"] == 0
    assert row["stone_rate"] == pytest.approx(1 / 3)


def test_evaluate_script_matchup():
    args = SimpleNamespace(player="planner", games=2, seed=0, opp_perf=1.0, jitter=.1)
    row = evaluate.matchup(None, "planner", args)
    # 同一策略换边、扰动跟随场地，两局互为镜像，分差抵消
    assert row["games"] == 2 and row["final_diff"] == 0
