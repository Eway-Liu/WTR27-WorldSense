"""跨模块回归：视觉纠错、战术输入、预测监督和自博弈。"""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import train
from common.config import Config
from common.detections import ActionRecord
from common.field import BLUE, RED, SITES, START
from common.rules import TOWER_STATES, tower_state_index
from common.worldstate import Holding, WorldState, intent_index
from simulation.arena.baselines import COMBINATIONS
from simulation.arena.sim import Sim, Tower
from simulation.frontends.self_info import SelfInfoSource
from simulation.learning import (future_targets, potential, rival_weight, sample_rivals, update_pool,
                                 update_rates)
from strategy.actions import FLIP_TOP, MIRROR, N_MACROS, PICK_BLOCK, PLACE_TOP, WAIT
from strategy.mask import mask
from strategy.model import Net
from strategy.obs import ACTION_INFO, ETA, OBS_DIM, UNCERTAINTY, encode
from strategy.tactics import derive
from strategy.towers import CONFIRM_FRAMES, CONFLICT_FRAMES, TowerBeliefs
from tests.strategy.test_beliefs import frame, info, model, tower_obs


def test_single_false_detection_and_confirmed_conflict_recover():
    tb = TowerBeliefs()
    wrong, empty = tower_obs(0, (RED,)), tower_obs(0)
    tb.observe(0, wrong)
    assert tb.locked[0] is None
    for _ in range(2):
        tb.observe(0, empty)
    assert tb.probs[0, 0] > .99
    for _ in range(CONFIRM_FRAMES):
        tb.observe(0, wrong)
    assert tb.locked[0] == tower_state_index((RED,), None)
    assert 0 < tb.probs[0, 0] < 1e-5
    for _ in range(CONFLICT_FRAMES - 1):
        tb.observe(0, empty)
        assert tb.probs[0, 0] < .01
    tb.observe(0, empty)
    assert tb.probs[0, 0] > .99


def test_logs_override_bad_same_frame_and_preserve_legal_growth():
    wm = model()
    wm.update(frame(9., towers=[tower_obs(4, (BLUE,))]))
    wm.update_self(info(9., [ActionRecord(("place", 4), 7., 9., True)]))
    for t in range(10, 17):
        wm.update(frame(t, towers=[tower_obs(4)]))
    # 对手可能已补中段，但不应推翻成功放置的红色塔基。
    probs = wm.state().towers[4].probs
    assert sum(p for p, (blocks, _) in zip(probs, TOWER_STATES) if blocks[:1] == (RED,)) > .999
    wm.update(frame(17, towers=[tower_obs(4, (RED, BLUE))]))
    assert wm.state().towers[4].probs[tower_state_index((RED, BLUE), None)] > .99


def test_false_unlock_does_not_delay_tr():
    wm = model()
    for _ in range(4):  # 重复同一时刻不算多帧
        wm.update(frame(2., towers=[tower_obs(i, (RED, RED), RED) for i in (0, 4)]))
    assert wm.state().supply.unlocked == 0
    assert wm.state().supply.next_delivery == Config().tr_first_delivery


def test_lost_stone_does_not_require_a_self_view():
    wm, sim, source = model(), Sim(), SelfInfoSource()
    sim.tick = 800
    sim.robots[RED].stone = sim.robots[BLUE].stone = True
    sim.events.append((79.9, RED, ("pick_stone",), True))
    wm.update_self(source.make(sim, RED, None, None, 0))
    assert wm.state().me.holding.stone
    sim._apply(sim.robots[BLUE], ("stone",))
    sim.tick += 1
    wm.update_self(source.make(sim, RED, None, None, 0))
    assert not wm.state().me.holding.stone and mask(wm.state(), sim.cfg)[PICK_BLOCK]
    assert not source.make(sim, RED, None, None, 0).stone_removed


def test_tactical_tower_value_and_unlock():
    cfg = Config()
    ws = WorldState.initial(RED, cfg, *START[RED], 0.)
    own = next(s.id for s in SITES if s.owner == RED)
    public = next(s.id for s in SITES if s.level == 2)
    ws.me.holding = Holding.known(0, True, False)
    for site, top in ((own, RED), (public, None)):
        ws.towers[site].probs[:] = 0
        ws.towers[site].probs[tower_state_index((RED, RED), top)] = 1.
    ws.t_remaining = .1
    ws.opponent.eta[intent_index("place_top", public)] = 10.
    a = derive(ws, cfg)
    m = PLACE_TOP + public
    assert a.unlock[m] == 1 and a.expected_gain[m] == 80 and not a.in_time[m]
    assert a.eta_advantage[m] == pytest.approx(10 - a.arrival[m])
    ws.towers[public].probs[:] = 0
    ws.towers[public].probs[tower_state_index((RED, RED), BLUE)] = 1.
    assert derive(ws, cfg).expected_gain[FLIP_TOP + public] == 160


def test_covariance_eta_and_tactics_reach_policy():
    cfg = Config()
    ws = model().state()
    a = encode(ws, cfg)
    ws.me.pose_cov[0, 0] = 400
    ws.opponent.pos_cov[0, 0] += 100
    ws.opponent.eta[0] = 1.5
    ws.tactics.finish_in[0] += 1
    b = encode(ws, cfg)
    assert np.isfinite(b).all()
    assert np.count_nonzero(a[UNCERTAINTY] != b[UNCERTAINTY]) == 2
    assert not np.array_equal(a[ETA], b[ETA])
    assert not np.array_equal(a[ACTION_INFO], b[ACTION_INFO])


def test_future_uses_only_next_success_after_current_frame_and_mirrors():
    sim = Sim()
    sim.events = [(1.9, RED, ("pick", "block"), True), (2., RED, ("flip", 1), False),
                  (2.1, BLUE, ("place", 0), True), (2.2, RED, ("climb",), True),
                  (4.9, RED, ("place", 1), True)]
    labels, delay = future_targets(sim, BLUE, [2., 5., 179.])
    assert list(labels) == [intent_index("place_block", MIRROR[1]), intent_index("other"), -1]
    assert delay.tolist() == pytest.approx([.6, -1., -1.])


def test_phase_reward_and_league():
    assert potential(20., 150.) < potential(20., 30.)
    assert potential(-20., 30.) == -potential(20., 30.)
    assert potential(900., 0.) == 0.
    rng = random.Random(9)
    pool = []
    for i in range(4):
        update_pool(pool, [], (i, {}), limit=4)
    for _ in range(20):
        update_pool(pool, [SimpleNamespace(rival=0, outcome=1.), SimpleNamespace(rival=1, outcome=0.)])
    assert sum(sample_rivals(pool, rng, 1)[0][0] == 1 for _ in range(100)) > 45
    update_pool(pool, [], (4, {}), limit=4)
    assert [x["iter"] for x in pool] == [1, 2, 3, 4]


def test_baseline_rates_favor_hard_rivals(monkeypatch):
    rates = {"easy": .5, "hard": .5, "unseen": .5}
    for _ in range(20):
        update_rates(rates, [SimpleNamespace(rival="easy", outcome=1.), SimpleNamespace(rival="hard", outcome=0.),
                             SimpleNamespace(rival=None, outcome=1.), SimpleNamespace(rival=5, outcome=1.)])
    assert rates["hard"] < .05 < rates["unseen"] == .5 < .95 < rates["easy"]
    assert rival_weight(rates["hard"]) > 5 * rival_weight(rates["easy"]) > 0

    # 采样按该权重选规则基线，并把名字记进对局供更新胜率
    monkeypatch.setattr(train, "P_SELF", 0.)
    state = train.cpu_state(Net(32))
    eps = train.collect((state, [], 32, 3, 0, {"planner": 0., "l2": 1.}))
    assert len(eps) == 3 and {e.rival for e in eps} <= {"planner", "l2"}


def test_selection_weights_both_groups():
    keys = train.LEGACY_KEYS + train.STRONG_KEYS
    dif = dict.fromkeys(keys, 10.)
    win = {k: float(k[0] in train.HARD) for k in keys}
    rank, ladder, strong = train.selection(win, dif)
    assert rank == (.5, .5, 10.) and (ladder, strong) == (1., 0.)
    # 不在选模名单里的原版基线不影响排名
    assert train.selection({**win, ("home", 1.0): 1.}, dif)[0] == rank
    win.update(dict.fromkeys(train.STRONG_KEYS, 1.))
    assert train.selection(win, dif)[0][0] == 1.


def test_resume_refuses_old_selection(tmp_path, monkeypatch):
    torch.save({"model": {}, "best": (.9,)}, tmp_path / "latest.pt")
    (tmp_path / "eval.csv").write_text("old")
    monkeypatch.setattr("sys.argv", ["train.py", "--device", "cpu", "--resume", "--run", str(tmp_path)])
    with pytest.raises(SystemExit):
        train.main()
    assert (tmp_path / "eval.csv").read_text() == "old"


def test_gaze_depends_on_selected_action():
    net = Net(32)
    obs, masks = torch.zeros(1, 3, OBS_DIM), torch.ones(1, 3, N_MACROS, dtype=torch.bool)
    act = torch.full((1, 3), WAIT)
    a, g1, *_ = net(obs, masks, macro=act)
    b, g2, *_ = net(obs, masks, macro=act + 1)
    assert torch.equal(a, b) and not torch.equal(g1, g2)


def test_explicit_cuda_never_silently_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        train.pick_device("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_ppo_update():
    net = Net(32)
    eps = train.collect((train.cpu_state(net), [], 32, 1, 12, {"planner": .5}))
    net.cuda()
    opt = torch.optim.Adam(net.parameters(), fused=True)
    for bf16 in ([False, True] if torch.cuda.is_bf16_supported() else [False]):
        metrics = train.update(net, opt, eps, "cuda", bf16)
        assert all(np.isfinite(x) for x in metrics.values())


def test_tiebreak_order(monkeypatch):
    sim = Sim()
    monkeypatch.setattr(sim, "scores", lambda: [400, 400])
    assert sim.winner() is None
    own = next(s.id for s in SITES if s.owner == RED)
    l2 = next(s.id for s in SITES if s.level == 2)
    sim.towers[own] = Tower([RED])
    assert sim.winner() == RED
    sim.towers[l2] = Tower([BLUE])
    assert sim.winner() == BLUE
    sim.towers[own] = Tower([RED, RED], RED)
    assert sim.winner() == RED
    sim.pedestal = BLUE
    assert sim.winner() == BLUE
    monkeypatch.setattr(sim, "scores", lambda: [405, 400])
    assert sim.winner() == RED


def test_eval_rotation_and_selection_keys():
    """选模对局每次都打，其余对手每 FULL_EVAL_EVERY 次打一次，且仍轮换覆盖全部两阶段组合。"""
    seen = set()
    for i in range(7 * train.FULL_EVAL_EVERY):
        keys, rotating = train.eval_keys(i)
        assert len(keys) == len(set(keys)) and set(train.SELECT_KEYS) <= set(keys)
        assert bool(rotating) == (i % train.FULL_EVAL_EVERY == 0)
        if rotating:
            assert set(train.LEGACY_KEYS) <= set(keys) and any(n in train.HOLDOUT for n in rotating)
        else:
            assert set(keys) == set(train.SELECT_KEYS)
        seen.update(rotating)
    assert seen == set(COMBINATIONS)
    table = dict.fromkeys(train.SELECT_KEYS, 0.5)
    assert train.selection(table, table)[0] == (0.5, 0.5, 0.5)   # 选模只用每次都打的对局


@pytest.mark.parametrize("games", [1, 2, 10, 25, 50])
def test_eval_chunks_keep_the_same_games(games):
    chunks = train.eval_chunks(games, 100)
    assert sum(n for n, _ in chunks) == games + games % 2
    assert all(n % 2 == 0 and n <= train.EVAL_CHUNK for n, _ in chunks)
    split = [(seed + i // 2, i % 2) for n, seed in chunks for i in range(n)]
    assert split == [(100 + i // 2, i % 2) for i in range(games + games % 2)]
