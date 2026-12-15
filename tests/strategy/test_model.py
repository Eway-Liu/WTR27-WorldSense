import numpy as np
import pytest
import torch

import train
from common.config import Config
from common.field import BLUE, RED, SITES, START
from common.worldstate import Holding, WorldState
from strategy.mask import mask as real_mask
from simulation.arena.baselines import make
from simulation.arena.match import play
from strategy.model import Net, NetPolicy, load_policy
from strategy.obs import OBS_DIM, OBS_VERSION
from strategy.actions import GAZE_SITE, MIRROR, N_GAZES, N_MACROS, PLACE_BLOCK, Decision


def batch(b, t, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(b, t, N_MACROS, generator=g) < 0.5
    mask[..., 0] = True
    return torch.randn(b, t, OBS_DIM, generator=g), mask


def test_initial_policy_is_near_uniform_over_legal_actions():
    torch.manual_seed(0)
    obs, mask = batch(4, 6)
    logits, gaze, v, h = Net()(obs, mask)
    assert logits.shape == (4, 6, N_MACROS) and gaze.shape == (4, 6, N_GAZES)
    assert v.shape == (4, 6) and h.shape == (1, 4, 256)
    p = logits.softmax(-1)
    assert (p[~mask] == 0).all()
    assert torch.allclose(p[mask], (1 / mask.sum(-1, keepdim=True)).expand_as(p)[mask], atol=0.01)
    # 注视目标不加掩码，初始在 17 个目标上接近均匀
    assert torch.allclose(gaze.softmax(-1), torch.full_like(gaze, 1 / N_GAZES), atol=0.01)


def test_memory_carries_across_decisions():
    torch.manual_seed(0)
    net = Net().eval()
    obs, mask = batch(1, 5)
    full, full_gaze, _, _ = net(obs, mask)
    h, out, out_gaze = None, [], []
    for i in range(5):  # 一步一步带着隐状态算，与整段一次算一致
        logits, gaze, _, h = net(obs[:, i:i + 1], mask[:, i:i + 1], h)
        out.append(logits)
        out_gaze.append(gaze)
    assert torch.allclose(torch.cat(out, 1), full, atol=1e-5)
    assert torch.allclose(torch.cat(out_gaze, 1), full_gaze, atol=1e-5)
    other = obs.clone()
    other[:, 0] += 1.0  # 只改第一次决策的观测，最后一次决策的输出也跟着变
    assert not torch.allclose(net(other, mask)[0][:, -1], full[:, -1])


def test_policy_resets_memory_for_a_new_match():
    torch.manual_seed(0)
    policy = NetPolicy(Net(32))
    sims = [play([policy, make("home")], seed=3) for _ in range(2)]
    assert sims[0].scores() == sims[1].scores()
    assert sims[0].events == sims[1].events


def test_policy_returns_real_frame_decision():
    torch.manual_seed(0)
    policy = NetPolicy(Net(32))
    sim = play([policy, policy], seed=1)
    assert sim.done and set(policy.h) == {0, 1}

    # 网络偏好网络视角下的"本方专属 i 号"：蓝方应得到真实编号的镜像建塔处
    i = next(s.id for s in SITES if s.owner == RED)
    net = Net(32)
    with torch.no_grad():
        net.pi.bias[PLACE_BLOCK + i] = 100.0
        net.gaze.targets.bias[GAZE_SITE + i] = 100.0
    for team in (RED, BLUE):
        x, y = START[team]
        ws = WorldState.initial(team, Config(), x, y, 0.0)
        ws.me.holding = Holding.known(1, False, False)
        d = NetPolicy(net)(ws)
        j = i if team == RED else MIRROR[i]
        assert d == Decision(PLACE_BLOCK + j, GAZE_SITE + j) and SITES[j].owner == team
        assert real_mask(ws, Config())[d.macro]


def test_checkpoint_records_architecture(tmp_path):
    torch.manual_seed(0)
    net = Net(64)
    path = tmp_path / "m.pt"
    torch.save({"model": net.state_dict(), "arch": net.arch()}, path)
    assert net.arch()["obs_version"] == OBS_VERSION == 7 and net.arch()["n_gazes"] == 17
    assert load_policy(path).net.hidden == 64
    obs, mask = batch(2, 3)
    assert torch.equal(load_policy(path).net(obs, mask)[0], net.eval()(obs, mask)[0])

    torch.save({"model": net.state_dict()}, path)  # 旧版检查点
    with pytest.raises(ValueError, match="不兼容"):
        load_policy(path)
    old = {k: v for k, v in net.arch().items() if k != "n_gazes"}
    torch.save({"model": net.state_dict(), "arch": {**old, "obs_version": 4, "obs_dim": 178}}, path)
    with pytest.raises(ValueError, match="观测版本 4.*重新训练"):
        load_policy(path)


def test_gae_discounts_by_elapsed_time():
    rew, val = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    g, gl = train.GAMMA, train.GAMMA * train.LAMBDA
    # 同样的回报，间隔越久折扣越多；与中间做了几次决策无关
    assert train.gae(rew, val, np.array([0.0, 5.0, 10.0]))[0] == pytest.approx(gl ** 10)
    assert train.gae(rew[1:], val[1:], np.array([0.0, 10.0]))[0] == pytest.approx(gl ** 10)
    val = np.array([0.0, 2.0, 0.0])
    adv = train.gae(np.zeros(3), val, np.array([0.0, 4.0, 6.0]))
    assert adv[1] == pytest.approx(-2.0)
    assert adv[0] == pytest.approx(g ** 4 * 2.0 + gl ** 4 * -2.0)


def test_collect_and_update_run():
    torch.manual_seed(0)
    net = Net(32)
    state = train.cpu_state(net)
    episodes = train.collect((state, [(5, state)], 32, 4, 0, {"planner": .5}))
    assert {e.rival for e in episodes} <= {None, 5, "planner"}
    assert episodes and all(e.future.shape == e.time.shape == e.delay.shape for e in episodes)
    for obs, msk, act, gaze, logp, val, rew, t, *_ in episodes:
        assert obs.shape == (len(act), OBS_DIM) and msk[np.arange(len(act)), act].all()
        assert gaze.shape == act.shape and ((0 <= gaze) & (gaze < N_GAZES)).all()
        assert (np.diff(t) > 0).all()
    # 采样时记下的 logp（两头之和）/ value 与训练时整段重算的一致（隐状态处理相同）
    obs, msk, act, gaze, logp, val, *_ = max(episodes, key=lambda e: len(e[2]))
    logits, gaze_logits, v, _ = net.eval()(torch.from_numpy(obs)[None], torch.from_numpy(msk)[None],
                                           macro=torch.from_numpy(act)[None])
    again = (torch.distributions.Categorical(logits=logits[0]).log_prob(torch.from_numpy(act))
             + torch.distributions.Categorical(logits=gaze_logits[0]).log_prob(torch.from_numpy(gaze)))
    np.testing.assert_allclose(again.detach().numpy(), logp, atol=1e-4)
    np.testing.assert_allclose(v[0].detach().numpy(), val, atol=1e-4)

    info = train.update(net, torch.optim.Adam(net.parameters(), lr=3e-4), episodes, "cpu")
    assert info["steps"] == sum(len(e[2]) for e in episodes)
    assert np.isfinite([info["v_loss"], info["entropy"]]).all()
    assert any(not torch.equal(a, b) for a, b in zip(state.values(), net.state_dict().values()))


def test_device_preference(monkeypatch):
    for cuda, mps, want in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        assert train.pick_device() == want


def test_evaluate_against_baseline_and_model():
    torch.manual_seed(0)
    state = train.cpu_state(Net(32))
    name, perf, wins, draws, diff = train.evaluate((state, 32, "random", 1.6, 4, 0))
    assert (name, perf) == ("random", 1.6) and 0 <= wins + draws <= 4
    # 同一个模型自己打自己：红蓝各半，分差互相抵消
    name, _, wins, draws, diff = train.evaluate((state, 32, ("best", state), 1.0, 4, 0))
    assert name == "best" and wins + draws <= 4
