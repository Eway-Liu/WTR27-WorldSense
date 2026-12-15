"""PPO 自博弈训练。

    python train.py --hours 1                 训练 1 小时，结果写到 runs/demo/
    python train.py --hours 12 --resume       从 runs/demo/latest.pt 接着训练
    tensorboard --logdir runs                 查看曲线

每轮由多个进程各打若干整局比赛（对手：当前自己 / 历史快照 / 规则基线），
每局对手 BR 的各项性能参数（移动速度、各动作耗时）各自在 1±OPP_PERF 内独立随机。
主进程做 PPO 更新，设备依次选 CUDA、MPS、CPU。

评估时使用配对场景换边，双方性能另加小幅扰动。best.pt 取选模总分最高者：原版强基线
（同速与让分阶梯各半）和两阶段强基线各占一半，同分时优先同速胜率，再比较平均分差。
另记录与当前 best.pt 的对战表现，以及对留出基线的胜率。
"""
import argparse
import csv
import copy
from functools import lru_cache, partial
import multiprocessing as mp
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from common.config import Config, eval_perf, random_perf
from simulation.learning import (Episode, future_targets, potential, rival_weight, sample_rivals, update_pool,
                                 update_rates)
from simulation.arena.baselines import HOLDOUT, LEGACY, TRAINING, rotating_opponents, make
from simulation.metrics import game_metrics, summarize
from simulation.process import use_full_speed
from simulation.arena.match import Match, play
from strategy.actions import GAZE_AUTO, Decision, gaze_to_real, to_real
from strategy.model import Net, NetPolicy, build
from strategy.obs import encode, encode_mask

GAMMA, LAMBDA = 0.999, 0.98     # 按比赛时间算：每秒的折扣（高层动作时长不等，不按决策次数）
CLIP, ENT_COEF, VF_COEF = 0.2, 0.01, 0.5
LR, EPOCHS, MINIBATCH = 3e-4, 4, 64  # MINIBATCH 为每批的决策序列（局）数
WIN_BONUS = 2.0
P_SELF, P_SNAPSHOT = 0.5, 0.2   # 其余对规则基线
MAX_SNAPSHOTS = 20
OPP_PERF = 0.3                  # 对手各性能参数系数的随机范围（各自独立）
EVAL_PERF = (1.0, 1.3, 1.6, 2.0)  # 评估时对手的性能系数（所有参数同一个）
HARD = ("flipper", "planner")     # 让分阶梯用的基线
STRONG = ("05-opportunistic-builder", "15-opportunistic-lookahead")  # 选模用的两阶段强基线
STRONG_PERF = (0.8, 1.0, 1.2)
LEGACY_KEYS = tuple((name, p) for p in EVAL_PERF for name in LEGACY)
STRONG_KEYS = tuple((name, p) for p in STRONG_PERF for name in STRONG)
SELECT_KEYS = tuple(k for k in LEGACY_KEYS if k[0] in HARD) + STRONG_KEYS  # 参与选模的对局，每次评估都打
FULL_EVAL_EVERY = 5             # 每多少次评估加打一次其余对手（只作诊断，不影响选模）
EVAL_CHUNK = 10                 # 评估任务的局数（偶数，保证配对换边）：拆细后各进程同时收工
SELECTION = "legacy+two-stage-1"  # 选模标准的版本，改标准时一并修改，旧成绩不可比


def pick_device(requested="auto"):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请检查 NVIDIA 驱动和 CUDA 版 PyTorch，或使用 --device cpu")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS 不可用")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=2)
def _template(hidden):
    return Net(hidden).eval()


def _net(state, hidden):
    net = copy.deepcopy(_template(hidden))
    net.load_state_dict(state)
    return net.eval()


def collect(args):
    """打 n_games 整局，返回学习方整局序列及赛后监督标签。rates 为学习方对各规则基线的胜率。

    macro / gaze 为网络视角编号，logp 为两个头的对数概率之和。
    """
    state, snapshots, hidden, n_games, seed, rates = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    nets = [_net(state, hidden)] + [_net(s, hidden) for _, s in snapshots]
    torch.manual_seed(seed)  # 不依赖进程复用、网络初始化与缓存命中情况

    games = []
    for g in range(n_games):
        u = rng.random()
        side = rng.randrange(2)
        ctrl = [0, 0]  # 每队的控制者：网络下标，或规则基线策略
        rival = None
        if u >= P_SELF:
            if u < P_SELF + P_SNAPSHOT and snapshots:
                ctrl[1 - side] = rng.randrange(1, len(nets))
                rival = snapshots[ctrl[1 - side] - 1][0]
            else:
                rival = rng.choices(list(rates), weights=[rival_weight(r) for r in rates.values()])[0]
                ctrl[1 - side] = make(rival, rng.randrange(1 << 30))
        perf = [1.0, 1.0]
        perf[1 - side] = random_perf(rng, OPP_PERF)
        truth = tuple(not isinstance(c, int) for c in ctrl)  # 规则基线读真值，只在动作结束或真值前提失效时决策
        games.append({"m": Match(seed=rng.randrange(1 << 30), perf=perf, truth=truth, light=True),
                      "ctrl": ctrl, "rival": rival, "traj": {t: [] for t in (0, 1) if ctrl[t] == 0}, "phi": [0., 0.],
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
                logits, val, h, ctx, sites, _ = nets[k].policy(
                    torch.from_numpy(obs)[:, None], torch.from_numpy(msk)[:, None],
                    torch.cat([g["h"][t] for g, t in batch], 1))
                dm = torch.distributions.Categorical(logits=logits[:, 0])
                act = dm.sample()
                gaze_logits = nets[k].gaze(ctx[:, 0], sites[:, 0], act)
                dg = torch.distributions.Categorical(logits=gaze_logits)
                gaze = dg.sample()
                logp, val = dm.log_prob(act) + dg.log_prob(gaze), val[:, 0]
            for i, (g, t) in enumerate(batch):
                sim = g["m"].sim
                g["h"][t] = h[:, i:i + 1]
                todo.append((g["m"], t, Decision(to_real(t, int(act[i])), gaze_to_real(t, int(gaze[i])))))
                if k:
                    continue
                traj, d = g["traj"][t], diff(sim, t)
                phi = potential(d, sim.cfg.match_time - sim.t)
                if traj:
                    traj[-1][6] = GAMMA ** (sim.t - traj[-1][7]) * phi - g["phi"][t]
                g["phi"][t] = phi
                traj.append([obs[i], msk[i], int(act[i]), int(gaze[i]), float(logp[i]), float(val[i]), 0.0, sim.t])
        for m, t, d in todo:
            m.assign(t, d)
        for g in live:
            sim = g["m"].sim
            if not sim.done:
                continue
            for t, traj in g["traj"].items():
                if traj:
                    winner = sim.winner()
                    outcome = 0.5 if winner is None else float(winner == t)
                    traj[-1][6] = WIN_BONUS * (2 * outcome - 1) - g["phi"][t]
                    data = tuple(np.array(x) for x in zip(*traj))
                    labels, delay = future_targets(sim, t, data[7])
                    out.append(Episode(*data, labels, delay, outcome, g["rival"]))
        live = [g for g in live if not g["m"].sim.done]
    return out


def evaluate(args, *, detailed=False):
    """返回 (对手名, 对手性能, 胜, 平, 平均分差)，detailed 时改为返回对手名、性能与逐局指标。

    opp 为规则基线名，或 ("best", 权重)：与另一个模型对战。模型对模型时双方都按概率采样，
    否则两个确定性策略每局几乎打成一样，胜率只取决于同 tick 抢先的随机数。
    """
    state, hidden, opp, opp_perf, n, seed = args
    torch.set_num_threads(1)
    if isinstance(opp, str):
        name, other, policy = opp, None, NetPolicy(_net(state, hidden))
    else:
        name, other = opp[0], NetPolicy(_net(opp[1], hidden), greedy=False)
        policy = NetPolicy(_net(state, hidden), greedy=False)
    games = []
    for i in range(n):
        side = i % 2
        pols = [None, None]
        pair = seed + i // 2
        torch.manual_seed(pair)
        pols[side], pols[1 - side] = policy, other or make(name, pair)
        sim = play(pols, seed=pair, perf=eval_perf(pair, side, opp_perf), light=True)
        games.append(game_metrics(sim, side))
    if detailed:
        return name, opp_perf, games
    return (name, opp_perf, sum(g["win_rate"] for g in games), sum(g["draw_rate"] for g in games),
            sum(g["final_diff"] for g in games) / n)


def eval_keys(index):
    """第 index 次评估（从 0 起）要打的 (对手, 性能)，以及本次轮换的两阶段对手（不是完整评估时为空）。"""
    if index % FULL_EVAL_EVERY:
        return list(SELECT_KEYS), []
    rotating = rotating_opponents(index // FULL_EVAL_EVERY)
    # 轮换对手可能与选模对手重复，去重以免同一批种子计两次
    return list(dict.fromkeys(LEGACY_KEYS + STRONG_KEYS + tuple((n, 1.0) for n in rotating))), rotating


def eval_chunks(games, seed):
    """把每种对手的局数（向上取偶数）拆成小任务 [(局数, 种子)]。对局与不拆时完全相同。"""
    games += games % 2
    return [(min(EVAL_CHUNK, games - i), seed + i // 2) for i in range(0, games, EVAL_CHUNK)]


def cell(value, spec=".3f"):
    """表格单元格，本次评估没有的项留空。"""
    return "" if value is None else format(value, spec)


def selection(win, dif):
    """选模成绩。win / dif 为 {(对手, 性能): 胜率 / 分差}，返回 (排名元组, 原版让分阶梯, 两阶段强基线胜率)。"""
    def avg(table, keys):
        return float(np.mean([table[k] for k in keys]))

    hard = [k for k in SELECT_KEYS if k[0] in HARD]
    ladder = avg(win, [k for k in hard if k[1] != 1.0])
    strong = avg(win, STRONG_KEYS)
    legacy = (avg(win, [k for k in hard if k[1] == 1.0]) + ladder) / 2
    standard = avg(win, [(name, 1.0) for name in HARD + STRONG])
    return ((legacy + strong) / 2, standard, avg(dif, SELECT_KEYS)), ladder, strong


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


def update(net, opt, episodes, device, bf16=False):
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
    future = pad([e.future for e in episodes], np.int64, -1)
    delay = pad([e.delay for e in episodes], np.float32, -1)
    outcome = torch.tensor([e.outcome for e in episodes], device=device, dtype=torch.float32)
    net.train()
    stats = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(n, device=device).split(MINIBATCH):
            valid = keep[idx]
            count = valid.sum()

            def mean(x):
                return (x * valid).sum() / count

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits, gaze_logits, v, _, aux = net(obs[idx], msk[idx], macro=act[idx], auxiliary=True)
            prediction, eta, win = aux
            dm = torch.distributions.Categorical(logits=logits, validate_args=False)
            dg = torch.distributions.Categorical(logits=gaze_logits, validate_args=False)
            # π(m,g|s) = π(m|s) π(g|s,m)。使用采样时的 m，包含两项概率。
            log_ratio = dm.log_prob(act[idx]) + dg.log_prob(gaze[idx]) - logp[idx]
            ratio = log_ratio.exp()
            a = adv[idx]
            pi_loss = -mean(torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a))
            v_loss = mean((v - ret[idx]).square())
            ent = mean(dm.entropy() + dg.entropy())
            labels = future[idx]
            known = (labels >= 0).sum().clamp_min(1)
            event_loss = F.cross_entropy(prediction.transpose(1, 2), labels, ignore_index=-1,
                                         reduction="sum") / known
            timed = delay[idx] >= 0
            time_loss = ((eta - delay[idx]).square() * timed).sum() / timed.sum().clamp_min(1)
            win_loss = mean(F.binary_cross_entropy_with_logits(
                win, outcome[idx, None].expand_as(win), reduction="none"))
            loss = pi_loss + VF_COEF * v_loss - ENT_COEF * ent + 0.1 * (event_loss + time_loss + win_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                stats.append(torch.stack([v_loss, ent, mean(ratio - 1 - log_ratio),
                                          mean(((ratio - 1).abs() > CLIP).float()), event_loss, time_loss,
                                          win_loss, (prediction.argmax(-1) == labels).sum() / known]))
    net.eval()
    names = ("v_loss", "entropy", "kl", "clip_frac", "event_loss", "time_loss", "win_loss", "event_accuracy")
    metrics = dict(zip(names, torch.stack(stats).mean(0).tolist()))
    return {**metrics, "steps": len(flat), "ep_return": float(np.mean([e.reward.sum() for e in episodes]))}


def cpu_state(net):
    """权重在 CPU 上的独立副本（net 本来就在 CPU 上时 .cpu() 不复制，快照会跟着训练一起变）。"""
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    ap.add_argument("--bf16", action="store_true", help="CUDA 上用 BF16 混合精度进行网络前向")
    ap.add_argument("--iterations", type=int, help="本次至多训练多少轮，便于基准测试")
    ap.add_argument("--hours", type=float, default=1.0, help="训练时长")
    ap.add_argument("--run", default="runs/demo", help="输出目录")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--games", type=int, default=32, help="每个进程每轮打的局数")
    ap.add_argument("--eval-every", type=int, default=10, help="每多少轮评估一次")
    ap.add_argument("--eval-games", type=int, default=50, help="评估时对每个基线打的局数")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not use_full_speed():
        print("警告：未能退出 Windows 省电模式，采样可能只用到能效核")
    device = pick_device(args.device)
    if args.bf16 and (device != "cuda" or not torch.cuda.is_bf16_supported()):
        ap.error("--bf16 需要支持 BF16 的 CUDA 设备")
    if min(args.workers, args.games, args.eval_every, args.eval_games) < 1:
        ap.error("进程数、对局数与评估间隔必须为正数")
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    os.makedirs(args.run, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    it, steps, best, snapshots, best_state = 0, 0, (-1.,), [], None
    rates = dict.fromkeys(TRAINING, 0.5)
    latest = os.path.join(args.run, "latest.pt")
    # 读到 CPU 上：快照和 best_state 要发给采样进程；优化器状态在 load_state_dict 时会跟到参数所在设备
    ck = torch.load(latest, map_location="cpu", weights_only=True) if args.resume else None
    if ck and ck.get("selection") != SELECTION:  # 旧排名与新标准不可比，也不能接着写旧表格
        if any(os.path.exists(os.path.join(args.run, f)) for f in ("best.pt", "eval.csv")):
            ap.error(f"{latest} 使用旧的选模标准。请把 latest.pt 单独复制到新目录，再用 --run 新目录 --resume 续训")
        ck["best"] = best
    net = (build(ck) if ck else Net()).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, fused=device == "cuda")
    if ck:
        for group in ck["opt"]["param_groups"]:
            group["fused"] = device == "cuda"
        opt.load_state_dict(ck["opt"])
        it, steps, best, snapshots = ck["iter"], ck["steps"], ck["best"], ck["snapshots"]
        best_state = ck.get("best_state")
        rates.update({k: v for k, v in ck.get("rates", {}).items() if k in rates})
        rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        if device == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
    stop_iter = it + args.iterations if args.iterations is not None else float("inf")

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(args.run)
    log_path = os.path.join(args.run, "eval.csv")
    stages_path = os.path.join(args.run, "eval_stages.csv")
    if not (args.resume and os.path.exists(log_path)):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["iter", "steps", "hours", "score", "ladder", "strong", "holdout", "mean_win",
                                    "vs_best"]
                                   + [f"{k}_{n}_x{p}" for k in ("win", "diff")
                                      for n, p in LEGACY_KEYS + STRONG_KEYS])
    print(f"device={device} workers={args.workers} games/iter={args.workers * args.games} run={args.run}")

    def save(path, full=True):
        ck = {"model": cpu_state(net), "arch": net.arch(), "iter": it, "steps": steps}
        if full:  # 续训需要的状态
            ck.update(rng=rng.getstate(), torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None)
            ck.update(opt=opt.state_dict(), best=best, snapshots=snapshots, best_state=best_state,
                      rates=rates, selection=SELECTION)
        torch.save(ck, path)

    cfg = Config()
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, use_full_speed) as pool:
        while it < stop_iter and time.time() - t0 < args.hours * 3600:
            state = cpu_state(net)
            jobs = [(state, sample_rivals(snapshots, rng), net.hidden, args.games,
                     rng.randrange(1 << 30), rates) for _ in range(args.workers)]
            tc = time.time()
            episodes = [e for part in pool.map(collect, jobs) for e in part]
            tc = time.time() - tc
            info = update(net, opt, episodes, device, args.bf16)
            it, steps = it + 1, steps + info["steps"]
            hours = (time.time() - t0) / 3600
            # 采样吞吐量：学习方的决策数、仿真 tick 数（每局都打满全场）按采样阶段的墙钟时间计
            dps = info["steps"] / tc
            tps = len(jobs) * args.games * round(cfg.match_time / cfg.dt) / tc
            for k in info:
                tb.add_scalar(f"train/{k}", info[k], steps)
            tb.add_scalar("perf/decisions_per_s", dps, steps)
            tb.add_scalar("perf/ticks_per_s", tps, steps)
            print(f"iter {it:5d}  steps {steps:10d}  {hours:5.2f}h  return {info['ep_return']:+.2f}"
                  f"  entropy {info['entropy']:.2f}  v_loss {info['v_loss']:.3f}"
                  f"  决策/s {dps:.0f}  tick/s {tps:.0f}", flush=True)
            update_rates(rates, episodes)
            for name, rate in rates.items():
                tb.add_scalar(f"rivals/{name}", rate, steps)
            update_pool(snapshots, episodes, (it, cpu_state(net)) if it % 5 == 0 else None, MAX_SNAPSHOTS)
            if it % args.eval_every == 0:
                state = cpu_state(net)
                keys, rotating = eval_keys(it // args.eval_every - 1)
                opponents = list(keys)
                if best_state is not None:  # 与当前 best.pt 对战
                    opponents.append((("best", best_state), 1.0))
                jobs = [(state, net.hidden, opp, p, n, seed) for opp, p in opponents
                        for n, seed in eval_chunks(args.eval_games, 100000000 + args.seed)]
                batches = {}
                for name, perf, games in pool.map(partial(evaluate, detailed=True), jobs, chunksize=1):
                    batches.setdefault((name, perf), []).extend(games)
                stats = {k: summarize(games) for k, games in batches.items()}
                win = {k: row["win_rate"] + row["draw_rate"] / 2 for k, row in stats.items()}
                dif = {k: row["final_diff"] for k, row in stats.items()}
                rank, ladder, strong = selection(win, dif)
                mean_win = holdout = None  # 只在完整评估时有
                if rotating:
                    mean_win = float(np.mean([win[k] for k in LEGACY_KEYS]))
                    holdout = float(np.mean([win[name, 1.0] for name in rotating if name in HOLDOUT]))
                vs_best = win.get(("best", 1.0))
                with open(stages_path, "w" if it == args.eval_every and not args.resume else "a", newline="") as f:
                    writer = csv.writer(f)
                    if not f.tell():
                        writer.writerow(["iter", "steps", "opponent", "perf", *next(iter(stats.values()))])
                    for (name, p), row in stats.items():
                        writer.writerow([it, steps, name, p, *row.values()])
                        for k, value in row.items():
                            if value is not None:
                                tb.add_scalar(f"stages_x{p}/{name}/{k}", value, steps)
                for name, p in keys:
                    tb.add_scalar(f"eval_x{p}/win_{name}", win[name, p], steps)
                    tb.add_scalar(f"eval_x{p}/diff_{name}", dif[name, p], steps)
                tb.add_scalar("eval/score", rank[0], steps)
                tb.add_scalar("eval/ladder", ladder, steps)
                tb.add_scalar("eval/strong", strong, steps)
                for k, value in (("holdout", holdout), ("mean_win", mean_win), ("win_vs_best", vs_best)):
                    if value is not None:
                        tb.add_scalar(f"eval/{k}", value, steps)
                with open(log_path, "a", newline="") as f:  # 本次没打的对手留空
                    csv.writer(f).writerow([it, steps, f"{hours:.3f}", *map(cell, (rank[0], ladder, strong, holdout,
                                                                                   mean_win, vs_best))]
                                           + [cell(win.get(k)) for k in LEGACY_KEYS + STRONG_KEYS]
                                           + [cell(dif.get(k), ".0f") for k in LEGACY_KEYS + STRONG_KEYS])
                for p in EVAL_PERF:
                    print(f"  eval 对手x{p}  " + "  ".join(f"{n_} {win[n_, p]:.0%} ({dif[n_, p]:+.0f})"
                                                           for n_ in LEGACY if (n_, p) in win), flush=True)
                for name in STRONG:
                    print(f"  eval {name}  " + "  ".join(
                        f"x{p} {win[name, p]:.0%} ({dif[name, p]:+.0f})" for p in STRONG_PERF))
                if rotating:
                    print("  eval 两阶段同速  " + "  ".join(f"{name} {win[name, 1.0]:.0%}" for name in rotating))
                print(f"  eval 选模总分 {rank[0]:.1%}  让分阶梯 {ladder:.1%}  两阶段强基线 {strong:.1%}"
                      + (f"  留出 {holdout:.1%}  原版平均 {mean_win:.1%}" if rotating else "")
                      + (f"  对 best.pt {vs_best:.0%}" if vs_best is not None else ""), flush=True)
                if rank > best:
                    best, best_state = rank, state
                    save(os.path.join(args.run, "best.pt"), full=False)
                save(latest)
    save(latest)
    tb.close()
    print(f"done -> {latest}")


if __name__ == "__main__":
    main()
