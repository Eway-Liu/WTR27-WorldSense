"""策略/价值网络，以及把模型文件包装成策略函数。"""
import torch
import torch.nn as nn

from .obs import OBS_DIM, encode, encode_mask, to_real
from .pilot import N_MACROS


class Net(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, N_MACROS)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs, mask):
        h = self.trunk(obs)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


class NetPolicy:
    """f(sim, team) -> 高层动作。greedy=False 时按概率采样。"""

    def __init__(self, net, greedy=True):
        self.net, self.greedy = net.eval(), greedy

    @torch.no_grad()
    def __call__(self, sim, team):
        obs = torch.from_numpy(encode(sim, team))[None]
        logits, _ = self.net(obs, torch.from_numpy(encode_mask(sim, team))[None])
        m = logits.argmax(-1) if self.greedy else torch.distributions.Categorical(logits=logits).sample()
        return to_real(team, int(m))


def load_policy(path, greedy=True):
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return NetPolicy(net, greedy)
