"""训练专用的赛后监督、回报和历史对手池。此模块不进入策略推理。"""
import math
from typing import NamedTuple

import numpy as np

from common.worldstate import FORECAST_SECONDS, intent_index
from strategy.actions import MIRROR

EVENTS = {"place": "place_block", "top": "place_top", "flip": "flip", "pick": "pick",
          "return": "return", "pick_stone": "pick_stone", "stone": "place_stone"}


class Episode(NamedTuple):
    obs: np.ndarray
    mask: np.ndarray
    macro: np.ndarray
    gaze: np.ndarray
    logp: np.ndarray
    value: np.ndarray
    reward: np.ndarray
    time: np.ndarray
    future: np.ndarray
    delay: np.ndarray
    outcome: float
    rival: int | str | None  # 历史快照的轮次、规则基线名，自博弈为 None


def future_targets(sim, team, times):
    """接下来 5 秒首次成功交互；other 表示无交互，-1 表示终场截尾无法判定。"""
    events = []
    for t, who, action, ok in sim.events:
        if who == team or not ok or action[0] not in EVENTS:
            continue
        site = None
        if action[0] in ("place", "top", "flip"):
            site = MIRROR[action[1]] if team else action[1]
        events.append((t + sim.cfg.dt, intent_index(EVENTS[action[0]], site)))
    labels = np.full(len(times), -1, dtype=np.int64)
    delay = np.full(len(times), -1., dtype=np.float32)
    j = 0
    for i, t in enumerate(times):
        while j < len(events) and events[j][0] <= t + 1e-8:
            j += 1
        if j < len(events) and events[j][0] <= t + FORECAST_SECONDS + 1e-8:
            labels[i] = events[j][1]
            delay[i] = (events[j][0] - t) / FORECAST_SECONDS
        elif t + FORECAST_SECONDS <= sim.cfg.match_time + 1e-8:
            labels[i] = intent_index("other")
    return labels, delay


def potential(diff, remaining):
    """早期积累分差，终局将大幅领先的边际价值压低，最后只结算胜负。"""
    return math.tanh(diff / (40. + min(160., remaining))) * min(1., remaining / 30.)


def rival_weight(rate):
    """历史胜率越低越常遇到，留出均匀探索权重。"""
    return 0.15 + (1. - rate) ** 2


def _track(rate, episodes, rival):
    results = [e.outcome for e in episodes if e.rival == rival]
    return 0.8 * rate + 0.2 * sum(results) / len(results) if results else rate


def update_rates(rates, episodes):
    """更新学习方对各规则基线的滑动胜率。"""
    for name in rates:
        rates[name] = _track(rates[name], episodes, name)


def sample_rivals(pool, rng, n=2):
    candidates = list(pool)
    selected = []
    while candidates and len(selected) < n:
        weights = [rival_weight(x["rate"]) for x in candidates]
        idx = rng.choices(range(len(candidates)), weights=weights)[0]
        x = candidates.pop(idx)
        selected.append((x["iter"], x["model"]))
    return selected


def update_pool(pool, episodes, snapshot=None, limit=20):
    for x in pool:
        x["rate"] = _track(x["rate"], episodes, x["iter"])
    if snapshot is not None:
        it, model = snapshot
        pool.append({"iter": it, "model": model, "rate": 0.5})
    if len(pool) > limit:
        # 留下最近一半和老版本里最难打的对手。
        del pool[max(range(len(pool) - limit // 2), key=lambda i: pool[i]["rate"])]
