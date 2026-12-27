"""An alternative architecture for search.dnn.ad-fields, ready for code review."""

import torch
from torch import nn


class GatedTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Linear(11, 16)
        self.gate = nn.Linear(11, 16)
        self.output = nn.Linear(16, 2)

    def forward(self, x):
        fields = x[:, :5]
        z = torch.cat((fields.sign() * fields.abs().log1p(), x[:, 5:]), dim=-1)
        return self.output(self.value(z).tanh() * self.gate(z).sigmoid())


def build(task):
    if task.id != "search.dnn.ad-fields":
        raise ValueError("This tower expects the ad-fields schema")
    return GatedTower()
