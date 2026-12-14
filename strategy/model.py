"""策略/价值网络，以及把模型文件包装成策略函数。"""
import math

import torch
import torch.nn as nn

from common.config import Config
from common.worldstate import FORECAST_SECONDS, N_INTENTS
from .active_sensing import ActiveSensing
from .actions import N_GAZES, N_MACROS, N_SITES, PICK_STONE, PLACE_BLOCK, Decision, gaze_to_real, to_real
from .obs import (ACTION_DIM, ACTION_INFO, OBS_DIM, OBS_VERSION, SITE_DIM, SITE_INFO,
                  TOWER_DIM, TOWERS, encode, encode_mask, real_intent)


def _ortho(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Net(nn.Module):
    """共享塔位编码、注意力汇聚、GRU、未来交互预测及条件式策略。"""

    def __init__(self, hidden=256):
        super().__init__()
        self.hidden = hidden
        width = 48
        self.site_id = nn.Parameter(torch.randn(N_SITES, 8) * 0.1)
        self.site = nn.Sequential(nn.Linear(TOWER_DIM + SITE_DIM + 3 * ACTION_DIM + 8, width),
                                  nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.query = nn.Linear(OBS_DIM, width)
        self.embed = nn.Sequential(_ortho(nn.Linear(OBS_DIM + width, hidden), 2 ** 0.5), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        for name, p in self.gru.named_parameters():
            nn.init.orthogonal_(p) if "weight" in name else nn.init.zeros_(p)
        self.future = nn.Linear(hidden, N_INTENTS)
        self.delay = nn.Linear(hidden, 1)
        self.win = nn.Linear(hidden, 1)
        self.fuse = nn.Linear(N_INTENTS + 2, hidden, bias=False)
        self.pi = _ortho(nn.Linear(hidden, N_MACROS), 0.01)
        self.site_query = _ortho(nn.Linear(hidden, 3 * width), 0.01)
        self.gaze = ActiveSensing(hidden, width)
        self.v = _ortho(nn.Linear(hidden, 1), 1.0)

    def policy(self, obs, mask, h=None):
        b, t, _ = obs.shape
        actions = obs[..., ACTION_INFO].reshape(b, t, N_MACROS, ACTION_DIM)
        local = actions[:, :, PLACE_BLOCK:PICK_STONE].reshape(b, t, 3, N_SITES, ACTION_DIM)
        features = torch.cat([obs[..., TOWERS].reshape(b, t, N_SITES, TOWER_DIM),
                              obs[..., SITE_INFO].reshape(b, t, N_SITES, SITE_DIM),
                              local.transpose(2, 3).flatten(3),
                              self.site_id.expand(b, t, -1, -1)], -1)
        sites = self.site(features)
        scale = sites.size(-1) ** -0.5
        weights = ((sites * self.query(obs).unsqueeze(-2)).sum(-1) * scale).softmax(-1)
        pooled = (sites * weights.unsqueeze(-1)).sum(-2)
        embedded = self.embed(torch.cat([obs, pooled], -1))
        # 循环状态始终为 FP32，CUDA 的低精度只用于投影和注意力。
        with torch.autocast("cuda", enabled=False):
            x, h = self.gru(embedded.float(), h)
        future = self.future(x).float()
        delay = self.delay(x).float().sigmoid()
        win = self.win(x).float()
        # 只回传预测值，监督标签从不进入策略。阻断策略梯度对预测语义的干扰。
        prediction = torch.cat([future.softmax(-1), delay, win.sigmoid()], -1)
        ctx = x + self.fuse(prediction.detach())
        q = self.site_query(ctx).reshape(b, t, 3, -1)
        scores = (q @ sites.transpose(-2, -1) * scale).flatten(2)
        logits = self.pi(ctx) + nn.functional.pad(scores, (PLACE_BLOCK, N_MACROS - PICK_STONE))
        logits = logits.float().masked_fill(~mask, -1e9)
        aux = (future, delay.squeeze(-1), win.squeeze(-1))
        return logits, self.v(ctx).squeeze(-1).float(), h, ctx, sites, aux

    def forward(self, obs, mask, h=None, macro=None, *, auxiliary=False):
        """采样时由 policy 先选动作。训练时传入实际动作重算条件注视概率。"""
        logits, v, h, ctx, sites, aux = self.policy(obs, mask, h)
        gaze = self.gaze(ctx, sites, logits.argmax(-1) if macro is None else macro).float()
        result = (logits, gaze, v, h)
        return (*result, aux) if auxiliary else result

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
                         "（战术特征与预测头已升级），与当前代码不兼容，需要重新训练")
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
        self.h, self.t, self.forecast = {}, {}, {}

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
        logits, _, self.h[team], ctx, sites, aux = self.net.policy(obs, msk, self.h.get(team))
        macro = self._pick(logits[0, 0])
        gaze = self.net.gaze(ctx, sites, torch.tensor([[macro]]))
        future, delay, win = aux
        probabilities = real_intent(team, future[0, 0].softmax(-1).numpy())
        self.forecast[team] = (probabilities, delay.item() * FORECAST_SECONDS, win.sigmoid().item())
        return Decision(to_real(team, macro), gaze_to_real(team, self._pick(gaze[0, 0])))


def load_policy(path, greedy=True):
    return NetPolicy(build(torch.load(path, map_location="cpu", weights_only=True)), greedy)
