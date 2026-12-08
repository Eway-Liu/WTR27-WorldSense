"""PPO 自博弈训练。

    python train.py --hours 1                 训练 1 小时，结果写到 runs/demo/
    python train.py --hours 12 --resume       从 runs/demo/latest.pt 接着训练
    tensorboard --logdir runs                 查看曲线

每轮由多个进程各打若干整局比赛（对手：当前自己 / 历史快照 / 规则基线），
每局对手 BR 的各项性能参数（移动速度、各动作耗时）各自在 1±OPP_PERF 内独立随机。
主进程做 PPO 更新，设备依次选 CUDA、MPS、CPU。

评估时对每个规则基线按对手性能系数 EVAL_PERF 各打一组。对规则基线的平均胜率很快就到
100%，分不出模型好坏，所以 best.pt 按"让分阶梯"选：对最强的两个基线（HARD）、对手所有
性能参数快 30% / 60% / 100% 时的平均胜率（其次分差）。另外记录新模型对当前 best.pt 的胜率。
"""
import argparse
import csv
import multiprocessing as mp
import os
import random
import time

import numpy as np
import torch

from common.config import Config, random_perf
from simulation.arena.baselines import NAMES, make
from simulation.arena.match import Match, play
from strategy.actions import GAZE_AUTO, Decision, gaze_to_real, to_real
from strategy.model import Net, NetPolicy, build
from strategy.obs import encode, encode_mask

GAMMA, LAMBDA = 0.999, 0.98     # 按比赛时间算：每秒的折扣（高层动作时长不等，不按决策次数）
CLIP, ENT_COEF, VF_COEF = 0.2, 0.01, 0.5
LR, EPOCHS, MINIBATCH = 3e-4, 4, 64  # MINIBATCH 为每批的决策序列（局）数
REWARD_SCALE, WIN_BONUS = 200.0, 1.0
P_SELF, P_SNAPSHOT = 0.5, 0.2   # 其余对规则基线
MAX_SNAPSHOTS = 20
OPP_PERF = 0.3                  # 对手各性能参数系数的随机范围（各自独立）
EVAL_PERF = (1.0, 1.3, 1.6, 2.0)  # 评估时对手的性能系数（所有参数同一个）
HARD = ("flipper", "planner")     # 让分阶梯用的基线


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _net(state, hidden):
    net = Net(hidden)
    net.load_state_dict(state)
    return net.eval()


def collect(args):
    """打 n_games 整局，返回学习方每条决策序列的 (obs, mask, macro, gaze, logp, val, rew, t)。

    macro / gaze 为网络视角编号，logp 为两个头的对数概率之和。
    """
    state, snapshots, hidden, n_games, seed = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    nets = [_net(state, hidden)] + [_net(s, hidden) for s in snapshots]

    games = []
    for g in range(n_games):
        u = rng.random()
        side = rng.randrange(2)
        ctrl = [0, 0]  # 每队的控制者：网络下标，或规则基线策略
        if u >= P_SELF:
            if u < P_SELF + P_SNAPSHOT and snapshots:
                ctrl[1 - side] = rng.randrange(1, len(nets))
            else:
                ctrl[1 - side] = make(rng.choice(NAMES), rng.randrange(1 << 30))
        perf = [1.0, 1.0]
        perf[1 - side] = random_perf(rng, OPP_PERF)
        truth = tuple(not isinstance(c, int) for c in ctrl)  # 规则基线读真值，只在动作结束或真值前提失效时决策
        games.append({"m": Match(seed=rng.randrange(1 << 30), perf=perf, truth=truth), "ctrl": ctrl,
                      "traj": {t: [] for t in (0, 1) if ctrl[t] == 0}, "diff": [0, 0],
                      "h": [torch.zeros(1, 1, hidden) for _ in (0, 1)]})  # 每队的 GRU 隐状态

    def diff(sim, t):
        s = sim.scores()
        return s[t] - s[1 - t]

    out, live = [], games
    while live:
        req, todo = [], []  # 先让所有队伍都选好动作再一起下达，同时决策的双方互相看不到
        for g in live:
            m = g["m"]
            m.run()
            for t in m.pending():
                if isinstance(g["ctrl"][t], int):
                    req.append((g, t))
                else:
                    todo.append((m, t, Decision(g["ctrl"][t](m.sim, t), GAZE_AUTO)))
        for k in range(len(nets)):
            batch = [(g, t) for g, t in req if g["ctrl"][t] == k]
            if not batch:
                continue
            wss = [(g["m"].world_state(t), g["m"].sim.cfg) for g, t in batch]
            obs = np.stack([encode(ws, cfg) for ws, cfg in wss])
            msk = np.stack([encode_mask(ws, cfg) for ws, cfg in wss])
            with torch.no_grad():
                logits, gaze_logits, val, h = nets[k](torch.from_numpy(obs)[:, None], torch.from_numpy(msk)[:, None],
                                                      torch.cat([g["h"][t] for g, t in batch], 1))
                dm = torch.distributions.Categorical(logits=logits[:, 0])
                dg = torch.distributions.Categorical(logits=gaze_logits[:, 0])
                act, gaze = dm.sample(), dg.sample()
                logp, val = dm.log_prob(act) + dg.log_prob(gaze), val[:, 0]
            for i, (g, t) in enumerate(batch):
                sim = g["m"].sim
                g["h"][t] = h[:, i:i + 1]
                todo.append((g["m"], t, Decision(to_real(t, int(act[i])), gaze_to_real(t, int(gaze[i])))))
                if k:
                    continue
                traj, d = g["traj"][t], diff(sim, t)
                if traj:
                    traj[-1][6] = (d - g["diff"][t]) / REWARD_SCALE
                g["diff"][t] = d
                traj.append([obs[i], msk[i], int(act[i]), int(gaze[i]), float(logp[i]), float(val[i]), 0.0, sim.t])
        for m, t, d in todo:
            m.assign(t, d)
        for g in live:
            sim = g["m"].sim
            if not sim.done:
                continue
            for t, traj in g["traj"].items():
                if traj:
                    d = diff(sim, t)
                    traj[-1][6] = (d - g["diff"][t]) / REWARD_SCALE + WIN_BONUS * np.sign(d)
                    out.append(tuple(np.array(x) for x in zip(*traj)))
        live = [g for g in live if not g["m"].sim.done]
    return out


def evaluate(args):
    """对一个对手打 n 局（红蓝各半），返回 (对手名, 对手性能, 胜, 平, 平均分差)。

    opp 为规则基线名，或 ("best", 权重)：与另一个模型对战。模型对模型时双方都按概率采样，
    否则两个确定性策略每局几乎打成一样，胜率只取决于同 tick 抢先的随机数。
    """
    state, hidden, opp, opp_perf, n, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if isinstance(opp, str):
        name, other, policy = opp, None, NetPolicy(_net(state, hidden))
    else:
        name, other = opp[0], NetPolicy(_net(opp[1], hidden), greedy=False)
        policy = NetPolicy(_net(state, hidden), greedy=False)
    wins = draws = total = 0
    for i in range(n):
        side = i % 2
        pols = [None, None]
        pols[side], pols[1 - side] = policy, other or make(name, seed + i)
        perf = [1.0, 1.0]
        perf[1 - side] = opp_perf
        s = play(pols, seed=seed + i, perf=perf).scores()
        d = s[side] - s[1 - side]
        wins, draws, total = wins + (d > 0), draws + (d == 0), total + d
    return name, opp_perf, wins, draws, total / n


def gae(rew, val, t):
    """按时间折扣的 GAE：相隔 dt 秒的两次决策之间折扣 GAMMA**dt、衰减 LAMBDA**dt。"""
    adv = np.zeros_like(rew)
    last = 0.0
    for i in reversed(range(len(rew))):
        if i + 1 < len(rew):
            dt = t[i + 1] - t[i]
            nxt = val[i + 1]
        else:  # 序列在终场结束，之后没有回报
            dt, nxt = 0.0, 0.0
        last = rew[i] + GAMMA ** dt * nxt - val[i] + (GAMMA * LAMBDA) ** dt * last
        adv[i] = last
    return adv


def update(net, opt, episodes, device):
    """每条决策序列作为一个整体过 GRU（从零隐状态算起），不同长度的序列补齐后按 keep 取有效步。"""
    n, steps = len(episodes), max(len(e[2]) for e in episodes)
    advs = [gae(e[6], e[5], e[7]) for e in episodes]
    flat = np.concatenate(advs)
    mean, std = flat.mean(), flat.std() + 1e-8

    def pad(xs, dtype, fill=0):
        out = np.full((n, steps) + xs[0].shape[1:], fill, dtype=dtype)
        for i, x in enumerate(xs):
            out[i, :len(x)] = x
        return torch.as_tensor(out, device=device)

    obs = pad([e[0] for e in episodes], np.float32)
    msk = pad([e[1] for e in episodes], bool, True)
    act = pad([e[2] for e in episodes], np.int64)
    gaze = pad([e[3] for e in episodes], np.int64)
    logp = pad([e[4] for e in episodes], np.float32)
    adv = pad([(a - mean) / std for a in advs], np.float32)
    ret = pad([a + e[5] for a, e in zip(advs, episodes)], np.float32)
    keep = pad([np.ones(len(e[2]), bool) for e in episodes], bool, False)
    net.train()
    for _ in range(EPOCHS):
        for idx in torch.randperm(n, device=device).split(MINIBATCH):
            k = keep[idx]
            logits, gaze_logits, v, _ = net(obs[idx], msk[idx])
            dm = torch.distributions.Categorical(logits=logits[k])
            dg = torch.distributions.Categorical(logits=gaze_logits[k])
            # 一次决策 = 高层动作与注视目标两个独立选择：比率用两头对数概率之和，熵也取两头之和
            log_ratio = dm.log_prob(act[idx][k]) + dg.log_prob(gaze[idx][k]) - logp[idx][k]
            ratio = log_ratio.exp()
            a = adv[idx][k]
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
            v_loss = (v[k] - ret[idx][k]).pow(2).mean()
            ent = (dm.entropy() + dg.entropy()).mean()
            loss = pi_loss + VF_COEF * v_loss - ENT_COEF * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
    net.eval()
    # kl / clip_frac：最后一批上新旧策略的差距，持续偏大说明每轮更新走得太远
    return {"steps": len(flat), "v_loss": v_loss.item(), "entropy": ent.item(),
            "kl": -log_ratio.mean().item(),
            "clip_frac": ((ratio - 1).abs() > CLIP).float().mean().item(),
            "ep_return": float(np.mean([e[6].sum() for e in episodes]))}


def cpu_state(net):
    """权重在 CPU 上的独立副本（net 本来就在 CPU 上时 .cpu() 不复制，快照会跟着训练一起变）。"""
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hours", type=float, default=1.0, help="训练时长")
    ap.add_argument("--run", default="runs/demo", help="输出目录")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--games", type=int, default=32, help="每个进程每轮打的局数")
    ap.add_argument("--eval-every", type=int, default=10, help="每多少轮评估一次")
    ap.add_argument("--eval-games", type=int, default=50, help="评估时对每个基线打的局数")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.run, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    it, steps, best, snapshots, best_state = 0, 0, -1.0, [], None
    latest = os.path.join(args.run, "latest.pt")
    # 读到 CPU 上：快照和 best_state 要发给采样进程；优化器状态在 load_state_dict 时会跟到参数所在设备
    ck = torch.load(latest, map_location="cpu", weights_only=True) if args.resume else None
    net = (build(ck) if ck else Net()).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    if ck:
        opt.load_state_dict(ck["opt"])
        it, steps, best, snapshots = ck["iter"], ck["steps"], ck["best"], ck["snapshots"]
        best_state = ck.get("best_state")

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(args.run)
    log_path = os.path.join(args.run, "eval.csv")
    if not (args.resume and os.path.exists(log_path)):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["iter", "steps", "hours", "ladder", "mean_win", "vs_best"]
                                   + [f"{k}_{n}_x{p}" for p in EVAL_PERF for k in ("win", "diff")
                                      for n in NAMES])
    print(f"device={device} workers={args.workers} games/iter={args.workers * args.games} run={args.run}")

    def save(path, full=True):
        ck = {"model": cpu_state(net), "arch": net.arch(), "iter": it, "steps": steps}
        if full:  # 续训需要的状态
            ck.update(opt=opt.state_dict(), best=best, snapshots=snapshots, best_state=best_state)
        torch.save(ck, path)

    cfg = Config()
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        while time.time() - t0 < args.hours * 3600:
            state = cpu_state(net)
            jobs = [(state, rng.sample(snapshots, min(2, len(snapshots))), net.hidden, args.games,
                     rng.randrange(1 << 30)) for _ in range(args.workers)]
            tc = time.time()
            episodes = [e for part in pool.map(collect, jobs) for e in part]
            tc = time.time() - tc
            info = update(net, opt, episodes, device)
            it, steps = it + 1, steps + info["steps"]
            hours = (time.time() - t0) / 3600
            # 采样吞吐量：学习方的决策数、仿真 tick 数（每局都打满全场）按采样阶段的墙钟时间计
            dps = info["steps"] / tc
            tps = len(jobs) * args.games * round(cfg.match_time / cfg.dt) / tc
            for k in ("v_loss", "entropy", "ep_return", "kl", "clip_frac"):
                tb.add_scalar(f"train/{k}", info[k], steps)
            tb.add_scalar("perf/decisions_per_s", dps, steps)
            tb.add_scalar("perf/ticks_per_s", tps, steps)
            print(f"iter {it:5d}  steps {steps:10d}  {hours:5.2f}h  return {info['ep_return']:+.2f}"
                  f"  entropy {info['entropy']:.2f}  v_loss {info['v_loss']:.3f}"
                  f"  决策/s {dps:.0f}  tick/s {tps:.0f}", flush=True)
            if it % 5 == 0:
                snapshots = (snapshots + [cpu_state(net)])[-MAX_SNAPSHOTS:]
            if it % args.eval_every == 0:
                state = cpu_state(net)
                keys = [(name, p) for p in EVAL_PERF for name in NAMES]
                per = max(1, args.workers // len(keys))
                n = -(-args.eval_games // per)
                jobs = [(state, net.hidden, name, p, n, rng.randrange(1 << 30))
                        for name, p in keys for _ in range(per)]
                if best_state is not None:  # 与当前 best.pt 对战
                    jobs.append((state, net.hidden, ("best", best_state), 1.0, n * per,
                                 rng.randrange(1 << 30)))
                res = pool.map(evaluate, jobs)
                win = {k: np.mean([(w + d / 2) / n for nm, p, w, d, _ in res if (nm, p) == k]) for k in keys}
                dif = {k: np.mean([x for nm, p, _, _, x in res if (nm, p) == k]) for k in keys}
                mean_win = float(np.mean(list(win.values())))
                hard = [(name, p) for p in EVAL_PERF[1:] for name in HARD]
                ladder = float(np.mean([win[k] for k in hard]))
                vs_best = [(w + d / 2) / (n * per) for nm, _, w, d, _ in res if nm == "best"]
                for name, p in keys:
                    tb.add_scalar(f"eval_x{p}/win_{name}", win[name, p], steps)
                    tb.add_scalar(f"eval_x{p}/diff_{name}", dif[name, p], steps)
                tb.add_scalar("eval/ladder", ladder, steps)
                tb.add_scalar("eval/mean_win", mean_win, steps)
                if vs_best:
                    tb.add_scalar("eval/win_vs_best", vs_best[0], steps)
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([it, steps, f"{hours:.3f}", f"{ladder:.3f}", f"{mean_win:.3f}",
                                            f"{vs_best[0]:.3f}" if vs_best else ""]
                                           + [x for p in EVAL_PERF for x in
                                              [f"{win[n_, p]:.3f}" for n_ in NAMES]
                                              + [f"{dif[n_, p]:.0f}" for n_ in NAMES]])
                for p in EVAL_PERF:
                    print(f"  eval 对手x{p}  " + "  ".join(f"{n_} {win[n_, p]:.0%} ({dif[n_, p]:+.0f})"
                                                           for n_ in NAMES), flush=True)
                print(f"  eval 让分阶梯 {ladder:.1%}  基线平均 {mean_win:.1%}"
                      + (f"  对 best.pt {vs_best[0]:.0%}" if vs_best else ""), flush=True)
                rank = ladder + float(np.mean([dif[k] for k in hard])) / 1e4  # 胜率相同时比分差
                if rank > best:
                    best, best_state = rank, state
                    save(os.path.join(args.run, "best.pt"), full=False)
                save(latest)
    save(latest)
    print(f"done -> {os.path.join(args.run, 'best.pt')}（让分阶梯最高）、{latest}（最新）")


if __name__ == "__main__":
    main()
