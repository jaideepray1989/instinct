"""Second version of the Architecture Search tasks.

The first version trained every model for 96 steps. Its definitions remain in
language.py, vision.py, recsys.py and structured.py so that saved sessions can
still be checked. This version trains for 384 steps, adds architecture choices
that improve on the starter and replaces three tasks. Unchanged workloads reuse
the original generators, seeds and data.
"""

from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import language, recsys, structured, vision
from .spec import Task

STEPS = 384
REPLACED = ("marked", "motif", "progression")
ORIGINAL = {
    task.slug: module
    for module in (language, recsys, structured, vision)
    for task in module.TASKS
    if task.suite == "search" and task.slug not in REPLACED
}

# New settings for tasks that keep their data. The starter never changes.
MENUS = {
    "byte": {"width": ("24", "48", "12")},
    "session-turn": {"copy": ("none", "counts")},
    "basket-compression": {"width": ("24", "12", "4"), "copy": ("none", "counts")},
    "bundle": {"features": ("raw", "products", "gaps", "squares", "distance")},
    "support-search": {
        "features": ("raw", "ranks", "standardized"),
        "width": ("32", "12", "4", "linear"),
    },
    "scan-pairs": {"encoder": ("linear", "mlp", "conv")},
    "thumbnail": {"upsample": ("bilinear", "nearest", "subpixel")},
    "digit-pooling": {"second": ("full", "grouped")},
}
NOTES = {
    "byte": "Widths range from 12 to 48.",
    "session-turn": "The counts option adds how often each genre and artist occurred to the decoder's scores.",
    "basket-compression": "The counts option adds how often each department and size occurred to the decoder's scores.",
    "bundle": "The distance option learns a projection of the coordinate gaps and passes on only its length.",
    "support-search": "The ranks option replaces each score with its rank among the candidates. A linear scorer has no hidden layer.",
    "scan-pairs": "The conv option uses two convolutional stages for each scan.",
    "thumbnail": "The subpixel option convolves the thumbnail and predicts four output pixels at each position.",
    "digit-pooling": "The grouped option doubles the channels of the second convolution and splits them into four groups.",
}


def _revise(task):
    problem = task.problem
    if task.slug in NOTES:
        problem += " " + NOTES[task.slug]
    choices = {**task.choices, **MENUS.get(task.slug, {})}
    return replace(task, steps=STEPS, choices=choices, problem=problem)


TASKS = [
    _revise(task)
    for module in dict.fromkeys(ORIGINAL.values())
    for task in module.TASKS
    if ORIGINAL.get(task.slug) is module and task.suite == "search"
]
TASKS += [
    Task(
        "nesting",
        "search",
        "slm",
        "What memory tracks the innermost open bracket?",
        "A stream of sixteen symbols opens and closes three types of bracket among filler symbols. "
        "Every closing bracket matches the most recent open one. Predict which type is still open "
        "at the innermost level. The most recently opened bracket is often closed already.",
        "Simulated bracket streams that finish with at least one bracket open.",
        "Independent streams from the same grammar.",
        "nll",
        {
            "mixer": ("conv", "gru", "attention"),
            "readout": ("mean", "gated", "last"),
            "width": ("24", "16", "12"),
        },
        steps=STEPS,
        lr=0.006,
    ),
    Task(
        "alerts",
        "search",
        "slm",
        "How can a monitor tell which service is still failing?",
        "Six services raise and resolve alerts in a stream of sixteen events, with unrelated events "
        "in between. Exactly one service has an alert that nobody resolved. Predict that service. "
        "One label in ten names a different service at random.",
        "Simulated alert streams with ten percent label noise.",
        "Independent streams with the same event mix and label noise.",
        "nll",
        {
            "mixer": ("conv", "gru", "attention"),
            "readout": ("mean", "gated", "last"),
            "width": ("24", "12"),
            "position": ("learned", "none"),
        },
        steps=STEPS,
        lr=0.006,
    ),
    Task(
        "tariff",
        "search",
        "tabular",
        "How should a pricing model read numeric fields with sharp cutoffs?",
        "Predict a charge from ten numeric fields. Most fields change the price at fixed thresholds "
        "and one surcharge applies only when two fields are both high. Choose how to encode each "
        "field, whether to keep a separate network per field and the hidden width.",
        "Simulated charges with fixed thresholds, one two-field surcharge and measurement noise.",
        "Independent records from the same tariff.",
        "rmse",
        {
            "encoding": ("raw", "bins", "periodic"),
            "body": ("dense", "additive", "crossed"),
            "width": ("32", "16", "8"),
        },
        steps=STEPS,
    ),
]


def _nesting(rng, n):
    """Tokens 0-2 open, 3-5 close and 6-9 are filler. The last bracket always closes."""
    rows, answers = [], []
    while len(rows) < n:
        stack, row, closed = [], [], False
        for _ in range(16):
            draw = rng.random()
            if draw < 0.42:
                stack.append(int(rng.integers(3)))
                row.append(stack[-1])
                closed = False
            elif draw < 0.80 and stack:
                row.append(3 + stack.pop())
                closed = True
            else:
                row.append(int(rng.integers(6, 10)))
        if stack and closed:
            rows.append(row)
            answers.append(stack[-1])
    return np.array(rows), np.array(answers)


def _alerts(rng, n, services=6):
    """Token k raises an alert for service k and k+6 resolves it. The rest are filler."""
    rows = np.arange(n)
    failing = rng.integers(services, size=n)
    service = rng.integers(services + 2, size=(n, 16))
    service[:, :services] = np.arange(services)
    service = rng.permuted(service, axis=1)
    resolved = rng.integers(2, size=(n, 16))
    for k in range(services):
        last = 15 - (service == k)[:, ::-1].argmax(axis=1)
        resolved[rows, last] = failing != k
    filler = rng.integers(2 * services, 16, size=(n, 16))
    x = np.where(service >= services, filler, service + services * resolved)
    wrong = (failing + rng.integers(1, services, size=n)) % services
    return x, np.where(rng.random(n) < 0.1, wrong, failing)


def _tariff(rng, n):
    fixed = np.random.default_rng(613)
    cutoffs = fixed.uniform(-1.6, 1.6, size=(8, 3))
    steps = fixed.choice([-1, 1], size=(8, 3)) * fixed.uniform(0.5, 1.0, size=(8, 3))
    x = rng.uniform(-2, 2, size=(n, 10))
    y = ((x[:, :8, None] > cutoffs) * steps).sum(axis=(1, 2)) - steps.sum() / 2
    y += 1.5 * ((x[:, 0] > 0.3) & (x[:, 1] > -0.2)) + 0.3 * x[:, 8]
    return x, y / 1.8 + rng.normal(0, 0.25, n)


_DATA = {"nesting": _nesting, "alerts": _alerts, "tariff": _tariff}


def data(task, split, seed):
    if task.slug in ORIGINAL:
        return ORIGINAL[task.slug].data(task, split, seed)
    n = 4096 if split == "train" else 1024
    x, y = _DATA[task.slug](np.random.default_rng(seed), n)
    if task.metric == "rmse":
        return torch.tensor(x, dtype=torch.float32), torch.tensor(
            y, dtype=torch.float32
        )
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def build(task, config):
    if task.slug in MODELS:
        return construct(task, config)
    return ORIGINAL[task.slug].build(task, config)


# Participant model
class Sequence(nn.Module):
    """Mix a sixteen-symbol stream and read out one prediction."""

    def __init__(self, classes, mixer, readout, width, position="learned"):
        super().__init__()
        d = int(width)
        self.kind = mixer
        self.pool = readout
        self.token = nn.Embedding(16, d)
        self.position = nn.Embedding(16, d) if position == "learned" else None
        if mixer == "gru":
            self.mix = nn.GRU(d, d, batch_first=True)
        elif mixer == "conv":
            self.mix = nn.Sequential(
                nn.Conv1d(d, d, 3, padding=1),
                nn.GELU(),
                nn.Conv1d(d, d, 3, padding=2, dilation=2),
            )
        else:
            self.mix = nn.MultiheadAttention(d, 2, batch_first=True)
        if readout == "gated":
            self.gate = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, classes)

    def forward(self, x):
        z = self.token(x)
        if self.position is not None:
            z = z + 0.35 * self.position(torch.arange(x.size(1)))
        if self.kind == "gru":
            h = self.mix(z)[0]
        elif self.kind == "conv":
            h = self.mix(z.transpose(1, 2)).transpose(1, 2)
        else:
            h = self.mix(z, z, z, need_weights=False)[0] + z
        if self.pool == "last":
            summary = h[:, -1]
        elif self.pool == "mean":
            summary = h.mean(1)
        else:
            summary = (self.gate(h).softmax(1) * h).sum(1)
        return self.head(self.norm(summary))


class Tariff(nn.Module):
    """Encode each numeric field, then combine them in one body."""

    def __init__(self, encoding, body, width):
        super().__init__()
        w = int(width)
        self.encoding = encoding
        self.body = body
        d = 1 if encoding == "raw" else 16
        if encoding == "bins":
            self.register_buffer("edges", torch.linspace(-2, 2, 17))
        elif encoding == "periodic":
            self.frequency = nn.Parameter(torch.randn(10, 8))
        if body == "dense":
            self.net = nn.Sequential(nn.Linear(10 * d, w), nn.SiLU(), nn.Linear(w, 1))
        else:
            self.fields = nn.ModuleList(
                nn.Sequential(nn.Linear(d, w // 2), nn.SiLU(), nn.Linear(w // 2, 1))
                for _ in range(10)
            )
        if body == "crossed":
            self.left = nn.Linear(10 * d, 4)
            self.right = nn.Linear(10 * d, 4)

    def forward(self, x):
        z = x.unsqueeze(-1)
        if self.encoding == "bins":
            low, high = self.edges[:-1], self.edges[1:]
            z = ((z - low) / (high - low)).clamp(0, 1)
        elif self.encoding == "periodic":
            angle = 2 * torch.pi * self.frequency * z
            z = torch.cat([angle.sin(), angle.cos()], -1)
        flat = z.flatten(1)
        if self.body == "dense":
            return self.net(flat).squeeze(-1)
        total = sum(net(z[:, i]) for i, net in enumerate(self.fields)).squeeze(-1)
        if self.body == "crossed":
            total = total + (self.left(flat) * self.right(flat)).sum(-1)
        return total


class Digits(nn.Module):
    """Two convolutional stages and a linear classifier over spatial bins."""

    def __init__(self, width, pool, second, bins):
        super().__init__()
        w = int(width)
        grouped = second == "grouped"
        out = 2 * w if grouped else w
        shrink = nn.MaxPool2d if pool == "max" else nn.AvgPool2d
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 3, padding=1),
            nn.ReLU(),
            shrink(2),
            nn.Conv2d(w, out, 3, padding=1, groups=4 if grouped else 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(int(bins)),
            nn.Flatten(),
            nn.Linear(out * int(bins) ** 2, 10),
        )

    def forward(self, x):
        return self.net(x)


class Pair(nn.Module):
    """Encode two scans and classify whether they show the same digit."""

    def __init__(self, encoder, weights, comparison):
        super().__init__()

        def scan():
            if encoder == "linear":
                return nn.Sequential(nn.Flatten(), nn.Linear(64, 16))
            if encoder == "mlp":
                return nn.Sequential(
                    nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16)
                )
            return nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(128, 16),
            )

        self.left = scan()
        self.right = scan() if weights == "separate" else None
        self.comparison = comparison
        size = 32 if comparison == "concatenate" else 16
        self.head = nn.Sequential(nn.Linear(size, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):
        a = self.left(x[:, :1])
        b = (self.left if self.right is None else self.right)(x[:, 1:])
        if self.comparison == "concatenate":
            return self.head(torch.cat((a, b), dim=1))
        return self.head((a - b).abs() if self.comparison == "absolute" else a * b)


class Thumbnail(nn.Module):
    """Restore 8×8 intensities from a 4×4 block average."""

    def __init__(self, width, upsample, path):
        super().__init__()
        w = int(width)
        self.upsample = upsample
        self.residual = path == "residual"
        layers = [nn.Conv2d(1, w, 3, padding=1), nn.ReLU()]
        if upsample == "subpixel":
            layers += [nn.Conv2d(w, 4, 3, padding=1), nn.PixelShuffle(2)]
        else:
            layers += [nn.Conv2d(w, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        subpixel = self.upsample == "subpixel"
        mode = "nearest" if subpixel else self.upsample
        large = F.interpolate(x, scale_factor=2, mode=mode)
        y = self.net(x if subpixel else large)
        return (y + large if self.residual else y).flatten(1)


class Slate(nn.Module):
    """Transform candidate features, then score every candidate the same way."""

    def __init__(self, inputs, features, width):
        super().__init__()
        self.mode = features
        self.project = None
        if features == "distance":
            self.project = nn.Linear(inputs // 2, inputs, bias=False)
        sizes = {"products": 3 * inputs // 2, "gaps": 3 * inputs // 2}
        d = {**sizes, "squares": inputs // 2, "distance": 1}.get(features, inputs)
        if width == "linear":
            self.net = nn.Linear(d, 1)
        else:
            w = int(width)
            self.net = nn.Sequential(nn.Linear(d, w), nn.SiLU(), nn.Linear(w, 1))

    def transform(self, x):
        if self.mode == "raw":
            return x
        if self.mode == "ranks":
            return x.argsort(1).argsort(1).to(x.dtype) / (x.size(1) - 1)
        if self.mode == "standardized":
            centered = x - x.mean(1, keepdim=True)
            return centered / x.std(1, keepdim=True, correction=0).clamp_min(1e-6)
        a, b = x.chunk(2, dim=-1)
        if self.mode == "products":
            return torch.cat([x, a * b], -1)
        if self.mode == "gaps":
            return torch.cat([x, (a - b).abs()], -1)
        if self.mode == "squares":
            return (a - b).square()
        return self.project(a - b).norm(dim=-1, keepdim=True)

    def forward(self, x):
        return self.net(self.transform(x)).squeeze(-1)


class Codes(nn.Module):
    """Joint log p(group, slot), optionally adding scaled counts of past codes."""

    def __init__(self, history, slot, width, copy):
        super().__init__()
        w = int(width)
        self.mode = history
        self.group = nn.Embedding(8, w)
        self.slot = nn.Embedding(8, w)
        if history == "attention":
            self.score = nn.Sequential(nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 1))
        self.coarse = nn.Linear(w, 8)
        self.local = slot == "local"
        self.fine = nn.Linear(w, 64 if self.local else 8)
        if not self.local:
            self.prior = nn.Parameter(torch.zeros(8, 8))
        self.scale = nn.Parameter(torch.ones(2)) if copy == "counts" else None

    def weights(self, events):
        if self.mode == "attention":
            return self.score(events).softmax(1)
        n = events.size(1)
        keep = {"mean": n, "last-three": 3, "last": 1}[self.mode]
        recent = torch.arange(n) >= n - keep
        return recent.float()[None, :, None].expand(len(events), -1, 1)

    def forward(self, x):
        group, slot = x[:, :, 0].long(), x[:, :, 1].long()
        events = self.group(group) + self.slot(slot)
        weights = self.weights(events)
        total = weights.sum(1)
        h = (events * weights).sum(1) / total
        coarse, fine = self.coarse(h), self.fine(h)
        fine = fine.view(-1, 8, 8) if self.local else fine[:, None] + self.prior
        if self.scale is not None:
            n = x.size(1)
            groups = (F.one_hot(group, 8) * weights).sum(1) * n / total
            slots = (F.one_hot(slot, 8) * weights).sum(1) * n / total
            coarse = coarse + self.scale[0] * groups
            fine = fine + self.scale[1] * slots[:, None]
        joint = coarse.log_softmax(-1)[:, :, None] + fine.log_softmax(-1)
        return joint.flatten(1)


MODELS = {
    "nesting": lambda config: Sequence(3, **config),
    "alerts": lambda config: Sequence(6, **config),
    "tariff": lambda config: Tariff(**config),
    "digit-pooling": lambda config: Digits(**config),
    "scan-pairs": lambda config: Pair(**config),
    "thumbnail": lambda config: Thumbnail(**config),
    "bundle": lambda config: Slate(12, **config),
    "support-search": lambda config: Slate(5, **config),
    "session-turn": lambda config: Codes(**config),
    "basket-compression": lambda config: Codes(**config),
}


def construct(task, config):
    return MODELS[task.slug](config)
