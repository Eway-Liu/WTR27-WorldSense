"""先选宏动作，再结合待更新的目标信息选择云台注视点。"""
import torch
from torch import nn

from .actions import N_GAZES, N_MACROS, N_SITES


class ActiveSensing(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.action = nn.Embedding(N_MACROS, 24)
        self.context = nn.Sequential(nn.Linear(hidden + 24, width), nn.Tanh())
        self.targets = nn.Linear(width, N_GAZES)
        self.query = nn.Linear(width, width)
        for layer in (self.targets, self.query):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, context, sites, macro):
        x = self.context(torch.cat([context, self.action(macro)], -1))
        logits = self.targets(x)
        interest = (sites * self.query(x).unsqueeze(-2)).sum(-1) / sites.size(-1) ** 0.5
        return logits + nn.functional.pad(interest, (1, N_GAZES - N_SITES - 1))
