"""视觉层单帧输出与车体自信息的数据结构。"""
from dataclasses import dataclass

import numpy as np

from common.worldstate import Holding, MacroStatus


@dataclass
class Localization:
    t: float
    x: float
    y: float
    yaw: float
    cov: np.ndarray   # 3x3


@dataclass
class TowerObs:
    site_id: int
    visible: tuple          # 底/中/顶三层的可见度
    base: np.ndarray        # 无 / 红 / 蓝
    middle: np.ndarray      # 无 / 红 / 蓝
    top: np.ndarray         # 无 / 红面朝上 / 蓝面朝上 / 侧面朝上


@dataclass
class PedestalObs:
    probs: np.ndarray       # 无 / 红 / 蓝


@dataclass
class TransferObs:
    owner: int
    blocks: np.ndarray      # blocks[k] = 数量为 k 的概率，长度 transfer_capacity + 1
    tops: np.ndarray
    stone: float


@dataclass
class MoverObs:
    x: float
    y: float
    cov: np.ndarray         # 2x2
    level: int              # 0 地面 / 1 L1 / 2 L2
    size: float
    score: float
    holding: Holding | None


@dataclass
class FrameDetections:
    t: float
    camera: str
    localization: Localization | None
    towers: list
    pedestal: PedestalObs | None
    transfers: list
    movers: list
    self_holding: Holding | None


@dataclass
class Odometry:
    t0: float
    t1: float
    dx: float     # 机体坐标系增量
    dy: float
    dyaw: float


@dataclass
class ActionRecord:
    action: tuple
    t_start: float
    t_end: float
    ok: bool


@dataclass
class SelfInfo:
    t: float
    team: int
    odometry: Odometry | None
    level: int
    gimbal: float
    gaze: int
    current: MacroStatus | None
    last: MacroStatus | None
    finished: list
    perf: dict
    stone_removed: bool = False   # 本机确认失效五色石已被取走
