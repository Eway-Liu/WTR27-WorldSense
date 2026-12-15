"""demo 的全部可调参数。人工操作与神经网络共用同一套。"""
import random
from dataclasses import dataclass

# 可以逐队单独调整的 BR 性能参数：移动速度和各原子动作的耗时
PERF_KEYS = ("robot_speed", "climb_time", "pick_time", "place_base_time", "place_middle_time",
             "place_top_time", "flip_time", "stone_pick_time", "stone_place_time", "return_time")

EVAL_JITTER = 0.1  # 评估时双方各性能参数的随机扰动幅度，避免固定性能下的对局几乎重复


def perf_factors(p):
    """性能系数 -> {参数名: 系数}。p 是一个数（所有参数同一个系数）或 {参数名: 系数}（没写的为 1）。

    系数 > 1 表示更强：移动速度乘、动作耗时除。
    """
    if isinstance(p, dict):
        return {k: float(p.get(k, 1.0)) for k in PERF_KEYS}
    return dict.fromkeys(PERF_KEYS, float(p))


def random_perf(rng, spread):
    """每个性能参数的系数各自在 1±spread 内独立随机。"""
    return {k: rng.uniform(1 - spread, 1 + spread) for k in PERF_KEYS}


def eval_perf(seed, side, opp_perf, spread=EVAL_JITTER):
    """评估一局的双方性能：被评估方在 side，对手整体乘 opp_perf。

    扰动只由 seed 决定并跟随场地一侧，同种子换边的两局互相抵消。
    """
    rng = random.Random(seed)
    perf = [random_perf(rng, spread) for _ in range(2)]
    perf[1 - side] = {k: v * opp_perf for k, v in perf[1 - side].items()}
    return perf


def action_perf_key(action, has_base=False):
    """动作对应的性能参数名；丢弃（远程暂停）耗时不受性能系数影响，返回 None。"""
    kind = action[0]
    if kind == "place":
        return "place_middle_time" if has_base else "place_base_time"
    return {"pick": "pick_time", "top": "place_top_time", "flip": "flip_time",
            "pick_stone": "stone_pick_time", "stone": "stone_place_time",
            "climb": "climb_time", "return": "return_time"}.get(kind)


@dataclass(frozen=True)
class Config:
    match_time: float = 180.0
    dt: float = 0.1

    # BR
    robot_radius: float = 350.0  # mm
    robot_speed: float = 1500.0   # mm/s，全向
    turn_speed: float = 3.14      # rad/s，车头航向的转向速度（全向底盘，航向独立于移动方向）
    face_tolerance: float = 0.35  # rad，建塔处 / 传递区 / 基座动作要求车头朝向目标的误差上限
    reach: float = 900.0          # 机器人中心到目标中心的最大操作距离（mm）
    carry_limit: int = 2
    arrive_time: float = 6.0      # 开局从启动区到达 L1 的耗时
    climb_time: float = 3.0       # L1 <-> L2
    pick_time: float = 1.5        # 传递区拿取，每个
    place_base_time: float = 2.0
    place_middle_time: float = 2.5
    place_top_time: float = 3.0
    flip_time: float = 5.0
    stone_pick_time: float = 1.5
    stone_place_time: float = 3.0
    fail_time_ratio: float = 0.5   # 前提不满足时，失败尝试耗时占该动作正常耗时的比例
    discard_pause_time: float = 10.0  # 丢弃地块：BR 被远程暂停，等队员取走（规则 5.1.3）
    return_time: float = 2.0       # 把手持物放回传递区
    decision_period: float = 1.0   # 决策层的决策周期（s）

    # TR：固定周期、固定顺序投放，每批为 (地块数, 天空块数)
    tr_first_delivery: float = 6.0
    tr_period: float = 12.0
    tr_cycle: tuple = ((2, 0), (1, 1))
    blocks_per_team: int = 20
    tops_per_team: int = 6
    transfer_capacity: int = 6    # 传递区最多同时存放的物品数，满了 TR 就等
    stone_fetch_time: float = 15.0  # 解锁保护法则后 TR 把五色石送到传递区的耗时

    # 分值（规则 8.1）
    carry_points: int = 5
    base_points: tuple = (10, 20)    # (L1, L2)
    middle_points: tuple = (20, 40)
    top_points: tuple = (40, 80)
    stone_points: int = 250
