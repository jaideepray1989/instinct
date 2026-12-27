"""Budgeted architecture experiments for time series, sets and mixed tables.

Real records are partitioned before any preprocessing or bag construction.
All synthetic parameters are either global constants or local to one example.
"""

import numpy as np
import torch
from torch import nn

from .spec import Task
from .structured import _real
from .vision import _digit_splits


def _task(family, slug, title, problem, source, shift, metric, views, *, compact=False):
    choices = {"view": views}
    if family == "temporal":
        choices.update(kernel=("3", "5"), readout=("mean", "extrema", "attention"))
    elif family == "sets":
        choices.update(
            pool=("mean", "moments", "attention"), encoder=("single", "stacked")
        )
    else:
        choices.update(block=("dense", "gated", "bilinear"), skip=("none", "linear"))
    choices.update(activation=("silu", "tanh"), width=("24", "16", "8"))
    return Task(
        slug,
        "plateau",
        family,
        title,
        problem,
        source,
        shift,
        metric,
        choices,
        track="perf" if compact else "quality",
        steps=96,
        lr=0.006,
    )


TASKS = [
    _task(
        "temporal",
        "rotor-band",
        "Which resonance band dominates the vibration trace?",
        "A single accelerometer records 32 samples from a rotating shaft. Identify one of "
        "three resonance bands despite changes in zero point and interference from the drive. "
        "No speed, phase or calibration metadata is available.",
        "Simulated noisy accelerometer traces with random phase, off-bin frequencies and a drive tone.",
        "New mountings introduce stronger slow drift and a wider range of sensor zero points.",
        "nll",
        ("wave", "demean", "increments", "spectrum"),
    ),
    _task(
        "temporal",
        "queue-depth",
        "How much work remains when spare capacity expires?",
        "Estimate a queue's final backlog in tens of jobs. The queue starts empty. Each of "
        "24 rows contains arrivals and nominal service capacity in jobs. Idle service cannot "
        "be banked, and the realized service rate varies. No queue lengths are observed.",
        "Simulated arrivals in periodic bursts, fluctuating service capacity and service efficiency.",
        "Longer, higher-amplitude arrival bursts replace short, frequent peaks.",
        "rmse",
        ("flows", "imbalance", "prefix", "suffix"),
    ),
    _task(
        "temporal",
        "coupling-switch",
        "Did two instruments become more or less coupled?",
        "Two meters share a disturbance of changing strength. From 24 synchronized pairs, "
        "classify whether their coupling rose, fell or stayed level. The location of a "
        "possible switch and the instrument offsets are unknown.",
        "Simulated paired Gaussian measurements with sample noise, unknown gains and changing correlation.",
        "Change points move toward the ends of the recording and the two gains diverge.",
        "nll",
        ("paired", "standardize", "agreement", "local-energy"),
    ),
    _task(
        "temporal",
        "motor-inertia",
        "Can a compact controller predict motor speed after a control hold?",
        "From 24 pairs of observed speed and command, predict speed three ticks ahead. "
        "The last command will be held constant. Motors differ in response time and friction. "
        "Only the observed trace is available to estimate both.",
        "Simulated driven first-order dynamics with nonlinear drag, command steps and measurement noise.",
        "Longer intervals between commands and a larger fraction of slow motors.",
        "rmse",
        ("absolute", "relative", "tracking-error", "velocity"),
        compact=True,
    ),
    _task(
        "sets",
        "clearance",
        "Can a neural model estimate collision risk for a cluster of vehicles?",
        "Each snapshot has eight unordered vehicles with planar coordinates, physical radius "
        "and speed. Estimate the worst safety margin after allowing for motion. Preserve "
        "permutation invariance. There are no vehicle IDs or pairwise labels.",
        "Simulated moving vehicles with noisy clearance measurements and speed-dependent buffer zones.",
        "The yard coordinate frame translates farther, and vehicle speeds increase.",
        "rmse",
        ("vehicle", "center", "pair-axis", "pair-distance"),
    ),
    _task(
        "sets",
        "clearing-price",
        "What price clears an unordered supply auction?",
        "Each of twelve bids supplies a price, quantity and the auction's common target "
        "fraction of total offered quantity. Predict the marginal price when the target is "
        "filled from the cheapest end. Bid order has no meaning.",
        "Simulated supply curves with random market levels, positive quantities and settlement noise.",
        "Large bids become more common, and demand moves closer to either end of the book.",
        "rmse",
        ("bids", "relative", "rank", "soft-supply"),
    ),
    _task(
        "sets",
        "digit-share",
        "Can a bag-level regressor learn the fraction of high digits?",
        "Eight unordered 8 by 8 scans form one document. Predict the fraction showing a "
        "digit from five through nine. Each row contains one flattened scan. Only the bag "
        "fraction is supervised. Keep the prediction invariant to scan order.",
        "UCI Optical Recognition of Handwritten Digits via scikit-learn. Scans split 999/399/399 "
        "by stratified row before constructing bags. Contrast and read noise are simulated.",
        "Held-out scans have lower contrast and uneven background illumination.",
        "rmse",
        ("pixels", "contrast", "edges", "profiles"),
    ),
    _task(
        "tabular",
        "assay-alcohol",
        "Can secondary assays substitute for a missing alcohol assay?",
        "Predict standardized alcohol content from the twelve remaining standardized wine "
        "measurements in their original order. Cultivar labels are unavailable to the "
        "network. Instruments may clip an unusually high or low reading.",
        "UCI Wine via scikit-learn, 178 samples split 60/20/20 by stratified row. "
        "Alcohol is removed from inputs. All means and scales are fitted on training rows.",
        "Independent held-out rows measured with tighter instrument saturation limits.",
        "rmse",
        ("raw", "signed-log", "quadratic", "hinges"),
    ),
    _task(
        "tabular",
        "clock-rate",
        "Which representation transfers across a pricing schedule?",
        "A row contains fractional time of day, fractional day of week and four standardized "
        "market indicators. Predict whether a customer accepts a quote. Demand varies "
        "smoothly across the clock boundary, and timing interacts with congestion.",
        "Simulated noisy binary choices with weekly and daily harmonics and congestion effects.",
        "A larger share of quotes arrives around midnight rather than in the middle of the day.",
        "nll",
        ("linear", "cycle", "harmonics", "periodic-bins"),
    ),
    _task(
        "tabular",
        "dual-gauge",
        "Which compact network can reconcile two disagreeing gauges?",
        "Two vendors report the same six quantities. A row stores six readings from each, "
        "followed by two positive uncertainty estimates in vendor order. Predict a continuous "
        "quality score without access to reference measurements or a third vendor.",
        "Simulated paired instruments with unequal, sample-dependent noise and a nonlinear quality target.",
        "The second vendor becomes the more precise source on most inspections.",
        "rmse",
        ("stack", "consensus", "precision", "sort-confidence"),
        compact=True,
    ),
]


def _trace(slug, rng, n, shift):
    time = np.arange(24)
    if slug == "rotor-band":
        t = np.arange(32) / 32
        y = rng.integers(3, size=n)
        pitch = 3.0 + 3.0 * y[:, None] + rng.uniform(-1, 1, (n, 1))
        phase = rng.uniform(0, 2 * np.pi, (n, 2))
        wave = np.sin(2 * np.pi * pitch * t + phase[:, :1])
        drive = 0.65 * np.cos(2 * np.pi * 1.5 * t + phase[:, 1:])
        bias = rng.normal(0, 1.3 if shift else 0.3, (n, 1))
        drift = rng.normal(0, 1.4 if shift else 0.25, (n, 1)) * (t - 0.5)
        x = wave + drive + bias + drift + rng.normal(0, 0.85, wave.shape)
        return x[..., None], y
    if slug == "queue-depth":
        length = rng.uniform(12, 19, (n, 1)) if shift else rng.uniform(6, 12, (n, 1))
        cycle = np.sin(time * (2 * np.pi / length) + rng.uniform(0, 2 * np.pi, (n, 1)))
        arrivals = rng.poisson(2.7 + (2.4 if shift else 1.7) * cycle)
        capacity = rng.uniform(1.6, 4.2, arrivals.shape)
        served = capacity * rng.uniform(0.8, 1.15, arrivals.shape)
        queue = np.zeros(n)
        for amount, service in zip(arrivals.T, served.T):
            queue = np.maximum(0, queue + amount - service)
        return np.stack((arrivals, capacity), axis=-1), queue / 10
    if slug == "coupling-switch":
        y = rng.integers(3, size=n)
        loc = rng.choice([5, 6, 18, 19], n) if shift else rng.integers(8, 17, n)
        rho = (y[:, None] - 1) * np.where(time < loc[:, None], -0.72, 0.72)
        u, v = rng.normal(size=(2, n, 24))
        signals = np.stack((u, u * rho + v * np.sqrt(1 - rho**2)), axis=2)
        gain = rng.lognormal(0, 0.4 if shift else 0.14, (n, 1, 2))
        return gain * signals + rng.normal(0, 0.36, (n, 1, 2)) + rng.normal(
            0, 0.25, signals.shape
        ), y
    if slug == "motor-inertia":
        slow = rng.random(n) < (0.75 if shift else 0.3)
        rate = rng.uniform(0.21, 0.42, n) * np.where(slow, 0.45, 1)
        drag = rng.uniform(0.015, 0.065, n)
        commands = rng.normal(size=(n, 24))
        for i in range(1, 24):
            hold = rng.random(n) < (0.83 if shift else 0.64)
            commands[hold, i] = commands[hold, i - 1]
        speed = rng.normal(0, 0.5, n)
        history = []
        for i in range(27):
            speed += rate * (commands[:, min(i, 23)] - speed) - drag * np.tanh(speed)
            speed += rng.normal(0, 0.03, n)
            history.append(speed.copy())
        observed = np.stack(history[:24], axis=1) + rng.normal(0, 0.05, commands.shape)
        return np.stack((observed, commands), axis=2), history[-1]
    raise ValueError(slug)


def _bag(slug, rng, n, split, shift):
    if slug == "clearance":
        points = rng.normal(size=(n, 8, 2))
        points += rng.normal(0, 2.5 if shift else 0.3, (n, 1, 2))
        radius = rng.uniform(0.05, 0.4, (n, 8))
        speed = rng.uniform(0, 1.8 if shift else 1.25, (n, 8))
        envelope = radius + 0.19 * speed**2
        i, j = np.triu_indices(8, 1)
        margin = (
            np.linalg.norm(points[:, i] - points[:, j], axis=2)
            - envelope[:, i]
            - envelope[:, j]
        )
        x = np.concatenate((points, radius[..., None], speed[..., None]), axis=2)
        return x, margin.min(1) + rng.normal(0, 0.035, n)
    if slug == "clearing-price":
        price = rng.normal(size=(n, 12)) + rng.normal(0, 0.8, (n, 1))
        size = rng.lognormal(0, 0.95 if shift else 0.55, price.shape)
        target = rng.beta(0.85 if shift else 2.0, 0.85 if shift else 2.0, (n, 1))
        ranking = price.argsort(1)
        totals = np.take_along_axis(size, ranking, axis=1).cumsum(1)
        ix = (totals < target * totals[:, -1:]).sum(1)
        marginal = np.sort(price, axis=1)[np.arange(n), ix]
        x = np.stack((price, size, np.broadcast_to(target, price.shape)), axis=2)
        return x, marginal + rng.normal(0, 0.075, n)
    if slug == "digit-share":
        scans, labels = _digit_splits()[split]
        ids = rng.integers(len(scans), size=(n, 8))
        scans = scans.reshape(len(scans), -1)[ids]
        contrast = (
            rng.uniform(0.4, 0.85, (n, 8, 1))
            if shift
            else rng.uniform(0.8, 1.1, (n, 8, 1))
        )
        bias = rng.uniform(0, 0.22 if shift else 0.04, (n, 8, 1))
        scans = scans * contrast + bias + rng.normal(0, 0.035, scans.shape)
        return np.clip(scans, 0, 1), (labels[ids] >= 5).mean(1)
    raise ValueError(slug)


def _table(slug, rng, n, split, shift):
    if slug == "assay-alcohol":
        features, _, partitions = _real("cultivar")
        z = features[partitions[split]]
        limit = rng.uniform(1.2, 1.8, z[:, 1:].shape) if shift else 2.8
        return np.clip(z[:, 1:], -limit, limit), z[:, 0]
    if slug == "clock-rate":
        shape = 0.48 if shift else 1.7
        day = rng.beta(shape, shape, n)
        week = rng.random(n)
        context = rng.normal(size=(n, 4))
        angle = 2 * np.pi * day
        score = (
            1.9 * np.cos(angle)
            + 0.9 * np.sin(2 * angle)
            + 1.3 * np.sin(2 * np.pi * week)
            + 1.1 * context[:, 0] * np.sin(angle)
            + 0.6 * context[:, 1]
            - 0.35 * context[:, 2]
        )
        return np.column_stack((day, week, context)), score > rng.logistic(size=n)
    if slug == "dual-gauge":
        z = rng.normal(size=(n, 6))
        noise = rng.uniform(0.12, 0.26, (n, 2))
        weak = (rng.random(n) < (0.2 if shift else 0.8)).astype(int)
        noise[np.arange(n), weak] += 0.8
        sensors = z[:, None, :] + noise[..., None] * rng.normal(size=(n, 2, 6))
        y = z[:, 0] + 0.7 * z[:, 1] + 0.6 * np.tanh(z[:, 3]) - 0.45 * z[:, 4] ** 2
        return np.column_stack((sensors.reshape(n, -1), noise)), y + rng.normal(
            0, 0.12, n
        )
    raise ValueError(slug)


def data(task, split, seed):
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    rng = np.random.default_rng(seed)
    n = 2048 if split == "train" else 768
    shift = split == "test"
    if task.family == "temporal":
        x, y = _trace(task.slug, rng, n, shift)
    elif task.family == "sets":
        x, y = _bag(task.slug, rng, n, split, shift)
    else:
        x, y = _table(task.slug, rng, n, split, shift)
    dtype = torch.float32 if task.metric == "rmse" else torch.long
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=dtype)


# Participant model
def _activation(name):
    return {"silu": nn.SiLU, "tanh": nn.Tanh}[name]()


class _Trace(nn.Module):
    """Shared local filters with the time or frequency coordinate made explicit."""

    def __init__(self, slug, view, kernel, readout, activation, width):
        super().__init__()
        self.view, self.readout = view, readout
        h, k = int(width), int(kernel)
        channels = {
            "rotor-band": 1,
            "queue-depth": 2,
            "coupling-switch": 2,
            "motor-inertia": 2,
        }[slug]
        outputs = 3 if slug in ("rotor-band", "coupling-switch") else 1
        self.features = nn.Sequential(
            nn.Conv1d(channels + 1, h, k, padding=k // 2),
            _activation(activation),
            nn.Conv1d(h, h, 3, padding=1),
            _activation(activation),
        )
        if readout == "attention":
            self.weight = nn.Linear(h, 1, bias=False)
        d = 2 * h if readout == "extrema" else h
        self.head = nn.Sequential(
            nn.Linear(d, h), _activation(activation), nn.Linear(h, outputs)
        )

    def represent(self, x):
        v = self.view
        if v == "demean":
            return x - x.mean(1, keepdim=True)
        if v == "increments":
            return x.diff(dim=1, prepend=x[:, :1])
        if v == "spectrum":
            return torch.fft.rfft(x, dim=1, norm="ortho").abs()
        if v in ("imbalance", "prefix", "suffix"):
            flow, nominal = x.unbind(-1)
            delta = flow - nominal
            if v == "prefix":
                delta = delta.cumsum(1) / 4
            if v == "suffix":
                delta = delta.flip(1).cumsum(1).flip(1) / 4
            return torch.stack((delta, nominal), dim=-1)
        if v in ("standardize", "agreement", "local-energy"):
            z = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-5)
            if v == "agreement":
                a, b = z.unbind(-1)
                return torch.stack((a * b, (a - b).abs()), dim=2)
            if v == "local-energy":
                a, b = z.unbind(-1)
                return torch.stack(((a + b).square(), (a - b).square()), dim=2)
            return z
        if v == "relative":
            return x - x[:, -1:, :1]
        if v in ("tracking-error", "velocity"):
            speed, command = x.unbind(-1)
            first = (
                speed
                if v == "tracking-error"
                else speed.diff(dim=1, prepend=speed[:, :1])
            )
            return torch.stack((first, command - speed), dim=2)
        return x

    def forward(self, x):
        seq = self.represent(x)
        clock = torch.linspace(-1, 1, seq.size(1), device=x.device, dtype=x.dtype)
        z = torch.cat((seq, clock[None, :, None].expand_as(seq[..., :1])), dim=2)
        h = self.features(z.transpose(1, 2)).transpose(1, 2)
        if self.readout == "extrema":
            pool = torch.cat((h.amin(1), h.amax(1)), dim=-1)
        elif self.readout == "attention":
            pool = (h * self.weight(h).softmax(1)).sum(1)
        else:
            pool = h.mean(1)
        pred = self.head(pool).squeeze(-1)
        if self.view in ("relative", "velocity"):
            pred = pred + x[:, -1, 0]
        return pred


class _Bag(nn.Module):
    """Encode records or symmetric pair features, then pool over the unordered axis."""

    def __init__(self, view, pool, encoder, activation, width):
        super().__init__()
        self.view, self.pool = view, pool
        dim = {
            "vehicle": 4,
            "center": 4,
            "pair-axis": 6,
            "pair-distance": 5,
            "bids": 3,
            "relative": 3,
            "rank": 4,
            "soft-supply": 4,
            "pixels": 64,
            "contrast": 64,
            "edges": 112,
            "profiles": 16,
        }[view]
        h = int(width)
        if view in ("pair-axis", "pair-distance"):
            self.register_buffer("pairs", torch.triu_indices(8, 8, offset=1))
        layers = [nn.Linear(dim, h), _activation(activation)]
        if encoder == "stacked":
            layers.extend([nn.Linear(h, h), _activation(activation)])
        self.encoder = nn.Sequential(*layers)
        if pool == "attention":
            self.weight = nn.Linear(h, 1, bias=False)
        self.head = nn.Sequential(
            nn.Linear(h * (2 if pool == "moments" else 1), h),
            _activation(activation),
            nn.Linear(h, 1),
        )

    def represent(self, x):
        v = self.view
        if v == "center":
            xy = x[..., :2]
            return torch.cat((xy - xy.mean(1, keepdim=True), x[..., 2:]), dim=-1)
        if v in ("pair-axis", "pair-distance"):
            i, j = self.pairs
            diff = (x[:, i] - x[:, j]).abs()
            space = diff[..., :2]
            if v == "pair-distance":
                space = space.norm(dim=-1, keepdim=True)
            summed = x[:, i, 2:] + x[:, j, 2:]
            return torch.cat((space, summed, diff[..., 2:]), dim=-1)
        if v in ("relative", "rank", "soft-supply"):
            price, size, fraction = x.unbind(-1)
            relative = price - price.mean(1, keepdim=True)
            values = [relative, size.log1p(), fraction]
            if v in ("rank", "soft-supply"):
                gaps = price.unsqueeze(2) - price.unsqueeze(1)
                if v == "rank":
                    level = (gaps > 0).to(x.dtype).mean(2)
                else:
                    weights = size / size.sum(1, keepdim=True).clamp_min(1e-5)
                    level = ((5 * gaps).sigmoid() * weights.unsqueeze(1)).sum(2)
                values.append(level)
            return torch.stack(values, dim=2)
        if v == "contrast":
            return (x - x.mean(2, keepdim=True)) / x.std(2, keepdim=True).clamp_min(
                1e-5
            )
        if v in ("edges", "profiles"):
            image = x.unflatten(2, (8, 8))
            if v == "profiles":
                return torch.cat((image.mean(2), image.mean(3)), dim=-1)
            return torch.cat(
                (image.diff(dim=2).flatten(2), image.diff(dim=3).flatten(2)), dim=2
            )
        return x

    def forward(self, x):
        h = self.encoder(self.represent(x))
        if self.pool == "moments":
            pool = torch.cat((h.mean(1), h.square().mean(1)), dim=1)
        elif self.pool == "attention":
            pool = (h * self.weight(h).softmax(1)).sum(1)
        else:
            pool = h.mean(1)
        y = self.head(pool).squeeze(-1)
        if self.view in ("relative", "rank", "soft-supply"):
            y = y + x[:, :, 0].mean(1)
        return y


class _Table(nn.Module):
    def __init__(self, slug, view, block, skip, activation, width):
        super().__init__()
        self.view, self.block = view, block
        dim = {
            "raw": 12,
            "signed-log": 12,
            "quadratic": 24,
            "hinges": 36,
            "linear": 6,
            "cycle": 8,
            "harmonics": 12,
            "periodic-bins": 20,
            "stack": 14,
            "consensus": 12,
            "precision": 12,
            "sort-confidence": 14,
        }[view]
        nout = 2 if slug == "clock-rate" else 1
        h = int(width)
        self.hidden = nn.Linear(dim, h)
        self.activation = _activation(activation)
        if block in ("gated", "bilinear"):
            self.control = nn.Linear(dim, h)
        self.output = nn.Linear(h, nout)
        self.direct = nn.Linear(dim, nout, bias=False) if skip == "linear" else None

    def represent(self, x):
        v = self.view
        if v == "signed-log":
            return x.sign() * x.abs().log1p()
        if v == "quadratic":
            return torch.cat((x, x.square()), dim=1)
        if v == "hinges":
            return torch.cat((x, (x - 0.5).relu(), (-x - 0.5).relu()), dim=1)
        if v in ("cycle", "harmonics", "periodic-bins"):
            t, extra = x[:, :2], x[:, 2:]
            if v == "periodic-bins":
                grid = torch.arange(8, device=x.device, dtype=x.dtype) / 8
                gap = (t.unsqueeze(-1) - grid + 0.5).remainder(1) - 0.5
                bumps = (-64 * gap.square()).exp().flatten(1)
                return torch.cat((bumps, extra), dim=1)
            angle = t * (2 * torch.pi)
            if v == "harmonics":
                angle = torch.cat((angle, 2 * angle), dim=1)
            return torch.cat((angle.cos(), angle.sin(), extra), dim=1)
        if v in ("consensus", "precision", "sort-confidence"):
            sensors, sigma = x[:, :12].reshape(-1, 2, 6), x[:, 12:]
            if v == "sort-confidence":
                uncertainty, idx = sigma.sort(1)
                ordered = sensors.gather(1, idx.unsqueeze(-1).expand_as(sensors))
                return torch.cat((ordered.flatten(1), uncertainty), dim=1)
            if v == "precision":
                weight = sigma.square().clamp_min(1e-5).reciprocal()
                weight = weight / weight.sum(1, keepdim=True)
                fused = (sensors * weight.unsqueeze(-1)).sum(1)
            else:
                fused = sensors.mean(1)
            return torch.cat((fused, (sensors[:, 0] - sensors[:, 1]).abs()), dim=1)
        return x

    def forward(self, x):
        v = self.represent(x)
        h = self.hidden(v)
        if self.block == "bilinear":
            h = h * self.control(v)
        h = self.activation(h)
        if self.block == "gated":
            h = h * self.control(v).sigmoid()
        y = self.output(h)
        if self.direct is not None:
            y = y + self.direct(v)
        return y.squeeze(-1)


def build(task, config):
    if task.family == "sets":
        return _Bag(**config)
    if task.family == "temporal":
        return _Trace(task.slug, **config)
    if task.family == "tabular":
        return _Table(task.slug, **config)
    raise ValueError(task.family)
