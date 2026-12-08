"""策略/价值网络，以及把模型文件包装成策略函数。"""
import math

import torch
import torch.nn as nn

from common.config import Config
from .actions import N_GAZES, N_MACROS, Decision, gaze_to_real, to_real
from .obs import OBS_DIM, OBS_VERSION, encode, encode_mask


def _ortho(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Net(nn.Module):
    """Linear -> GRU -> 高层动作头 / 注视目标头 / 价值头。GRU 的隐状态在一局内延续，记住之前的决策与观测。"""

    def __init__(self, hidden=256):
        super().__init__()
        self.hidden = hidden
        self.embed = nn.Sequential(_ortho(nn.Linear(OBS_DIM, hidden), 2 ** 0.5), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        for name, p in self.gru.named_parameters():
            nn.init.orthogonal_(p) if "weight" in name else nn.init.zeros_(p)
        self.pi = _ortho(nn.Linear(hidden, N_MACROS), 0.01)  # 初始策略在合法动作上接近均匀
        self.gaze = _ortho(nn.Linear(hidden, N_GAZES), 0.01)  # 注视目标不加掩码
        self.v = _ortho(nn.Linear(hidden, 1), 1.0)

    def forward(self, obs, mask, h=None):
        """obs (B, T, OBS_DIM)、mask (B, T, N_MACROS) 为 B 局各 T 次决策；h (1, B, hidden) 为
        隐状态，None 表示从一局的开头算起。返回高层动作 logits (B, T, N_MACROS)、
        注视目标 logits (B, T, N_GAZES)、value (B, T)、新的 h。"""
        x, h = self.gru(self.embed(obs), h)
        return self.pi(x).masked_fill(~mask, -1e9), self.gaze(x), self.v(x).squeeze(-1), h

    def arch(self):
        """网络结构与观测版本，随权重一起存进检查点。"""
        return {"obs_version": OBS_VERSION, "obs_dim": OBS_DIM, "n_actions": N_MACROS,
                "n_gazes": N_GAZES, "hidden": self.hidden}


def build(ck):
    """按检查点里记录的结构建网络并载入权重；与当前代码不兼容时报错。"""
    arch = ck.get("arch")
    if arch is None:
        raise ValueError("检查点没有记录网络结构（旧版模型），与当前代码不兼容，需要重新训练")
    if arch.get("obs_version", 0) < OBS_VERSION:
        raise ValueError(f"检查点的观测版本 {arch.get('obs_version')} 旧于当前的 {OBS_VERSION}"
                         "（决策层已改为只读 WorldState），与当前代码不兼容，需要重新训练")
    now = {**Net(1).arch(), "hidden": arch["hidden"]}
    if arch != now:
        raise ValueError(f"检查点与当前代码不兼容，需要重新训练：检查点 {arch}，当前 {now}")
    net = Net(arch["hidden"])
    net.load_state_dict(ck["model"])
    return net


class NetPolicy:
    """WorldState 策略：policy(ws) -> 真实编号的 Decision。greedy=False 时两个头都按概率采样。

    策略只看得到 WorldState，所以隐状态按队伍记；同一队的 ws.t 比上次小说明换了一局，自动清零。
    """

    def __init__(self, net, greedy=True, cfg=None):
        self.net, self.greedy, self.cfg = net.eval(), greedy, cfg or Config()
        self.h, self.t = {}, {}

    def _pick(self, logits):
        return int(logits.argmax(-1) if self.greedy else torch.distributions.Categorical(logits=logits).sample())

    @torch.no_grad()
    def __call__(self, ws):
        team = ws.team
        if ws.t < self.t.get(team, -math.inf):
            self.h.pop(team, None)
        self.t[team] = ws.t
        obs = torch.from_numpy(encode(ws, self.cfg))[None, None]
        msk = torch.from_numpy(encode_mask(ws, self.cfg))[None, None]
        logits, gaze, _, self.h[team] = self.net(obs, msk, self.h.get(team))
        return Decision(to_real(team, self._pick(logits[0, 0])), gaze_to_real(team, self._pick(gaze[0, 0])))


def load_policy(path, greedy=True):
    return NetPolicy(build(torch.load(path, map_location="cpu", weights_only=True)), greedy)
