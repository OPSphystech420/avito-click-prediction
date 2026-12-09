"""Несколько прогнозов MLP с общими матрицами весов."""

import torch
from torch import nn


class EnsembleLinear(nn.Module):
    def __init__(self, size, width, members, random_input=False):
        super().__init__()
        self.linear = nn.Linear(size, width, bias=False)
        scale = torch.ones(members, size)
        if random_input:
            scale.bernoulli_(.5).mul_(2).sub_(1)
        self.input_scale = nn.Parameter(scale)
        self.output_scale = nn.Parameter(torch.ones(members, width))
        self.bias = nn.Parameter(torch.zeros(members, width))

    def forward(self, x):
        return self.linear(x * self.input_scale) * self.output_scale + self.bias


class SharedHead(nn.Module):
    def __init__(self, size, members=4):
        super().__init__()
        self.layers = nn.Sequential(
            EnsembleLinear(size, 128, members, random_input=True),
            nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.18),
            EnsembleLinear(128, 64, members),
            nn.SiLU(), nn.Dropout(.15),
            EnsembleLinear(64, 1, members),
        )

    def forward(self, x):
        return self.layers(x[:, None, :]).squeeze(-1)
