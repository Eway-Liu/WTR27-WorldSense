"""比赛规则里与实现无关的纯函数：建塔计分、永久解锁条件、TR 投放批次。"""
from .field import BLUE, RED, SITES

BLOCK, TOP = "block", "top"


def construction_scores(cfg, towers, pedestal):
    scores = [0, 0]
    for site, tower in zip(SITES, towers):
        lv = site.level - 1
        for owner, points in zip(tower.blocks, (cfg.base_points, cfg.middle_points)):
            scores[owner] += points[lv]
        if tower.top is not None:
            scores[tower.top] += cfg.top_points[lv]
    if pedestal is not None:
        scores[pedestal] += cfg.stone_points
    return scores


def protected(full_site_ids):
    """规则 3.6.1/3.6.2：同时有两座全塔且至少一座在公共建塔处，永久解锁。"""
    return len(full_site_ids) >= 2 and any(SITES[i].owner is None for i in full_site_ids)


def next_batch(cfg, delivered, batch_idx):
    """下一批 TR 投放：返回 (地块数, 天空块数, 新 batch_idx)，已全部送完返回 None。

    会跳过已经送完的品类；新 batch_idx 是本批投放成功之后的下标（调用方投放成功才采用）。
    """
    for _ in cfg.tr_cycle:
        nb, nt = cfg.tr_cycle[batch_idx % len(cfg.tr_cycle)]
        nb = min(nb, cfg.blocks_per_team - delivered[BLOCK])
        nt = min(nt, cfg.tops_per_team - delivered[TOP])
        if nb + nt:
            return nb, nt, batch_idx + 1
        batch_idx += 1
    return None


# 塔的 15 个合法状态 (blocks, top)：空；1 块；2 块；2 块加塔顶（每种 2 块组合依次加红、蓝顶）
_PAIRS = ((RED, RED), (RED, BLUE), (BLUE, RED), (BLUE, BLUE))
TOWER_STATES = (((), None),
                *(((c,), None) for c in (RED, BLUE)),
                *((p, None) for p in _PAIRS),
                *((p, top) for p in _PAIRS for top in (RED, BLUE)))
N_TOWER_STATES = len(TOWER_STATES)
_STATE_INDEX = {s: i for i, s in enumerate(TOWER_STATES)}


def tower_state_index(blocks, top):
    return _STATE_INDEX[(tuple(blocks), top)]
