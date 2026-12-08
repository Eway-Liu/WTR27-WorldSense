"""策略/价值网络，以及把模型文件包装成策略函数。"""
import torch
import torch.nn as nn

from strategy.actions import N_MACROS, to_real

from .obs import OBS_DIM, OBS_VERSION, encode, encode_mask


def _ortho(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Net(nn.Module):
    """Linear -> GRU -> 策略头 / 价值头。GRU 的隐状态在一局内延续，记住之前的决策与观测。"""

    def __init__(self, hidden=256):
        super().__init__()
        self.hidden = hidden
        self.embed = nn.Sequential(_ortho(nn.Linear(OBS_DIM, hidden), 2 ** 0.5), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        for name, p in self.gru.named_parameters():
            nn.init.orthogonal_(p) if "weight" in name else nn.init.zeros_(p)
        self.pi = _ortho(nn.Linear(hidden, N_MACROS), 0.01)  # 初始策略在合法动作上接近均匀
        self.v = _ortho(nn.Linear(hidden, 1), 1.0)

    def forward(self, obs, mask, h=None):
        """obs (B, T, OBS_DIM)、mask (B, T, N_MACROS) 为 B 局各 T 次决策；h (1, B, hidden) 为
        隐状态，None 表示从一局的开头算起。返回 logits (B, T, N_MACROS)、value (B, T)、新的 h。"""
        x, h = self.gru(self.embed(obs), h)
        return self.pi(x).masked_fill(~mask, -1e9), self.v(x).squeeze(-1), h

    def arch(self):
        """网络结构与观测版本，随权重一起存进检查点。"""
        return {"obs_version": OBS_VERSION, "obs_dim": OBS_DIM, "n_actions": N_MACROS,
                "hidden": self.hidden}


def build(ck):
    """按检查点里记录的结构建网络并载入权重；与当前代码不兼容时报错。"""
    arch = ck.get("arch")
    if arch is None:
        raise ValueError("检查点没有记录网络结构（旧版模型），与当前代码不兼容，需要重新训练")
    now = {**Net(1).arch(), "hidden": arch["hidden"]}
    if arch != now:
        raise ValueError(f"检查点与当前代码不兼容，需要重新训练：检查点 {arch}，当前 {now}")
    net = Net(arch["hidden"])
    net.load_state_dict(ck["model"])
    return net


class NetPolicy:
    """f(sim, team) -> 高层动作。greedy=False 时按概率采样。隐状态按对局记，换了一局自动清零。"""

    def __init__(self, net, greedy=True):
        self.net, self.greedy = net.eval(), greedy
        self.sim, self.h = None, {}

    @torch.no_grad()
    def __call__(self, sim, team):
        if sim is not self.sim:
            self.sim, self.h = sim, {}
        obs = torch.from_numpy(encode(sim, team))[None, None]
        msk = torch.from_numpy(encode_mask(sim, team))[None, None]
        logits, _, self.h[team] = self.net(obs, msk, self.h.get(team))
        logits = logits[0, 0]
        m = logits.argmax(-1) if self.greedy else torch.distributions.Categorical(logits=logits).sample()
        return to_real(team, int(m))


def load_policy(path, greedy=True):
    return NetPolicy(build(torch.load(path, map_location="cpu", weights_only=True)), greedy)
