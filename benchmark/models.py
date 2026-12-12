"""Small, trainable next-event recommenders. Neither the KB nor the proposer enters training."""
import torch
from torch import nn
import torch.nn.functional as F

from protocol import bits


class NextItem(nn.Module):
    def __init__(self, family, recipe, train, width=32):
        super().__init__()
        long_window, drop, _, self.option_a, self.option_b = bits(recipe)
        self.family = family
        self.window = 20 if long_window else 5
        self.drop = nn.Dropout(0.3 if drop else 0.)
        count = len(train["pop"])
        self.emb = nn.Embedding(count, width)
        nn.init.normal_(self.emb.weight, std=0.15)
        if family == "gr":
            self.groups, self.slots = 32, (count + 31) // 32
            order = train["order"] if self.option_a else torch.arange(count)
            # Consecutive ranks map to balanced bins, not a padded final bin.
            inverse = order.argsort()
            boundaries = torch.tensor([0])
            sizes = [count]
            for _ in range(5):
                sizes = [s for n in sizes for s in ((n+1)//2, n//2)]
            sizes = torch.tensor(sizes)
            boundaries = torch.cat([boundaries, sizes.cumsum(0)[:-1]])
            group = torch.repeat_interleave(torch.arange(self.groups), sizes)[inverse]
            self.register_buffer("code", group*self.slots + inverse - boundaries[group])
            self.register_buffer("invalid", torch.arange(self.slots)[None, :] >= sizes[:, None])
            self.coarse = nn.Linear(width, self.groups)
            # Separate slot distributions for each possible first token.
            self.fine = nn.Linear(width, self.groups*self.slots)
            if self.option_b:
                self.gru = nn.GRU(width, width, batch_first=True)
        elif family == "slm":
            self.register_buffer("text", train["text"])
            self.projection = nn.Linear(self.text.size(1), width)
            if self.option_b:
                self.projection = nn.Sequential(self.projection, nn.GELU(), nn.Linear(width, width))
        elif family == "dnn":
            self.tower = nn.Sequential(nn.Linear(width, width), nn.GELU())
            self.readout = nn.Linear(width, count)
            if self.option_a:
                self.readout.weight = self.emb.weight
            if self.option_b:
                self.residual = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width))
        else:
            raise ValueError(family)

    def forward(self, x):
        table = self.emb.weight
        if self.family == "slm":
            table = table + self.projection(self.text)
        x = x[:, -self.window:]
        valid = (x >= 0).unsqueeze(-1)
        seq = F.embedding(x.clamp_min(0), table) * valid
        if self.family == "gr" and self.option_b:
            # Move valid events to the left and read the last valid GRU state.
            lengths = valid.squeeze(-1).sum(1)
            pos = torch.arange(x.shape[1])[None, :] + x.shape[1] - lengths[:, None]
            aligned = seq[torch.arange(len(x))[:, None], pos.clamp_max(x.shape[1]-1)]
            h = self.gru(aligned)[0][torch.arange(len(x)), lengths - 1]
        else:
            h = seq.sum(1) / valid.sum(1).clamp_min(1)
        h = self.drop(h)
        if self.family == "gr":
            first = self.coarse(h).log_softmax(1)
            slots = self.fine(h).view(-1, self.groups, self.slots)
            second = slots.masked_fill(self.invalid, -torch.inf).log_softmax(2)
            return (first[:, :, None] + second).flatten(1).index_select(1, self.code)
        if self.family == "slm":
            if self.option_a:
                return (F.normalize(h) @ F.normalize(table).T) * 10.
            return h @ table.T
        h = self.tower(h)
        if self.option_b:
            h = h + self.residual(h)
        return self.readout(h)
