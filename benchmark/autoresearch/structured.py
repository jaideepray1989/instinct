"""Small supervised experiments on tables, sequences and unordered observations.

The real data use fixed, disjoint partitions and train-only preprocessing.
The simulators generate independent examples, with globally fixed mechanisms.
Test-only distribution shifts never enter fitting or architecture selection.
"""

from functools import lru_cache

import numpy as np
import torch
from sklearn import datasets
from sklearn.model_selection import train_test_split
from torch import nn

from .spec import Task

TASKS = [
    Task(
        "cultivar",
        "search",
        "tabular",
        "How small can a wine classifier be with thirteen chemical measurements?",
        "An instrument must classify samples into three cultivars from standardized assays. "
        "Choose the hidden width and whether to modulate each hidden unit with a learned input gate. "
        "Keep all thirteen measurements.",
        "scikit-learn Wine, 178 samples, stratified 60/20/20 split.",
        "Public test partition from the same collection.",
        "accuracy",
        {"block": ("dense", "gated"), "width": ("24", "12", "6", "3")},
        track="perf",
    ),
    Task(
        "progression",
        "search",
        "tabular",
        "What kind of nonlinear correction helps predict progression in a small cohort?",
        "Predict a standardized one-year progression score from ten baseline measurements. "
        "Compare a dense hidden layer with per-feature nonlinearities and an optional direct "
        "linear path. No additional patient measurements are available.",
        "scikit-learn Diabetes, 442 patients, random 60/20/20 split. Train-only target z scores.",
        "Public test partition from the same collection.",
        "rmse",
        {
            "body": ("dense", "additive"),
            "activation": ("relu", "tanh", "silu"),
            "shortcut": ("none", "linear"),
        },
    ),
    Task(
        "panel-outage",
        "transfer",
        "tabular",
        "How can a classifier handle an entire block of missing measurements?",
        "Predict the specimen class from thirty standardized measurements in three blocks "
        "of ten. A second input channel marks which measurements are available. Choose how "
        "to represent missing values and whether to encode blocks separately.",
        "scikit-learn Wisconsin diagnostic breast cancer, 569 samples, stratified 60/20/20 split. "
        "Simulated missing entries, one in five on average in development.",
        "An entire measurement block occasionally fails alongside isolated omissions.",
        "nll",
        {"missing": ("zero", "sentinel", "flags", "gated"), "encoder": ("joint", "blocks")},
    ),
    Task(
        "load-coupling",
        "transfer",
        "tabular",
        "Which feature interactions predict failures under heavier loads?",
        "Sixteen normalized measurements describe an industrial inspection. The effect "
        "of a load can depend on the sign of another signal. Learn a binary failure score "
        "without access to the equipment settings that generated each outcome.",
        "Simulated inspection readings with a noisy binary response to pairwise loads and a linear term.",
        "Several loads vary over a wider operating range.",
        "accuracy",
        {"interactions": ("none", "products", "bilinear", "cross"), "width": ("24", "12")},
    ),
    Task(
        "material-grades",
        "transfer",
        "tabular",
        "How much of a strength predictor should different materials share?",
        "Estimate strength from eight process readings and one of three known material grades. "
        "The grades have different response curves and one is relatively rare. Choose where "
        "to specialize the predictor and how many hidden units to retain.",
        "Simulated process measurements with shared and grade-dependent coefficients and measurement noise.",
        "Production shifts toward the grade least common in the training records.",
        "rmse",
        {"sharing": ("concatenate", "heads", "separate", "soft-routing"), "width": ("24", "10")},
        track="perf",
    ),
    Task(
        "demand-cycle",
        "search",
        "temporal",
        "Can a compact model forecast several points of the next demand cycle?",
        "From three consecutive eight-sample cycles forecast the next four demand readings. "
        "Compare linear and hidden-layer mappings and choose whether to forecast changes "
        "relative to the previous cycle. No future readings are available.",
        "Simulated cyclic demand with independent phases, random harmonics, a local slope and white noise.",
        "Public test windows drawn independently from the same process.",
        "rmse",
        {
            "layout": ("flat", "shared-phase"),
            "output": ("direct", "seasonal-residual"),
            "width": ("32", "8", "linear"),
        },
        track="perf",
    ),
    Task(
        "pulse-direction",
        "transfer",
        "temporal",
        "How can a detector recognize a pulse regardless of when it arrives?",
        "Classify the direction of a short bipolar pulse inside 32 noisy readings. "
        "Choose a receptive field and a temporal readout. The pulse location is unavailable.",
        "Simulated signed pulses with random strength and position in independent noise.",
        "Triggers occur nearer the beginning or end of the capture.",
        "accuracy",
        {"kernel": ("3", "7"), "pool": ("flatten", "mean", "max", "attention")},
    ),
    Task(
        "trend",
        "transfer",
        "temporal",
        "How can a forecaster cope with changes in sensor scale and offset?",
        "A sensor records a short trend with a weak oscillation and measurement noise. "
        "Forecast four future readings from sixteen past readings. All normalization "
        "and reference levels must come from the observed window.",
        "Simulated affine drift with randomized sinusoidal perturbations and sensor gain.",
        "New sensors have larger offsets and different amplification.",
        "rmse",
        {"coordinates": ("raw", "last", "standardized", "increments"), "body": ("linear", "nonlinear")},
    ),
    Task(
        "irregular",
        "transfer",
        "temporal",
        "How should a runoff forecast represent irregularly spaced rainfall?",
        "Estimate the current runoff response from the last twelve rainfall events. "
        "Each record contains precipitation and elapsed time since the event. Choose "
        "a clock representation and how to aggregate past events.",
        "Simulated storm histories with stochastic gaps and a two-timescale drainage response.",
        "Longer dry intervals separate rain events.",
        "rmse",
        {"clock": ("age", "log-age", "index"), "response": ("joint", "shared", "decay")},
    ),
    Task(
        "lead-lag",
        "transfer",
        "temporal",
        "Which instrument leads when two noisy signals track the same process?",
        "Two synchronized channels record 24 samples each. One channel responds a few "
        "samples later than the other. Predict the leading channel without seeing the lag "
        "or a clean reference trace.",
        "Simulated paired channels observing a common random process with one to three steps of delay.",
        "Sensor gains and channel offsets vary more widely at deployment.",
        "accuracy",
        {
            "comparison": ("flat", "convolution", "correlation", "contrast"),
            "scale": ("raw", "per-channel"),
        },
    ),
    Task(
        "batch-defect",
        "search",
        "sets",
        "Which pooling rule can flag a single bad part in an unordered batch?",
        "A batch contains twelve pieces with four inspection readings each. Only the "
        "batch has a pass or fail label. Learn a permutation-invariant detector and "
        "decide where to combine evidence from different parts.",
        "Simulated inspections. Half the batches in expectation contain one jointly shifted part.",
        "Public test batches sampled independently under the same inspection conditions.",
        "accuracy",
        {"pool": ("mean", "max", "attention", "logmeanexp"), "projection": ("shallow", "deep")},
    ),
    Task(
        "freight",
        "transfer",
        "sets",
        "How should a parcel model estimate energy for larger shipments?",
        "Predict total handling energy from unordered packages with weight, volume and "
        "travel distance. The fourth channel marks valid packages. The batch may contain "
        "padding, which must never contribute to the estimate.",
        "Simulated shipments of three to eight parcels in development, with nonlinear per-parcel costs.",
        "Incoming shipments contain more packages than any development shipment.",
        "rmse",
        {"aggregation": ("mean", "sum", "mean-count", "additive"), "width": ("16", "8")},
    ),
    Task(
        "geometry",
        "transfer",
        "sets",
        "How can a point-cloud classifier identify elongated shapes in a new frame?",
        "A camera returns 24 unordered planar detections from one object. Distinguish "
        "round from elongated point clouds despite variation in position and orientation. "
        "The camera supplies neither the center nor the viewing angle.",
        "Simulated rotated elliptical and isotropic Gaussian clouds of comparable overall size.",
        "The camera origin changes and the long axes cover unfamiliar orientations.",
        "accuracy",
        {"coordinates": ("raw", "centered", "radius", "quadratic"), "summary": ("mean", "extrema")},
    ),
    Task(
        "contaminated",
        "transfer",
        "sets",
        "How should a sensor network estimate position when some nodes malfunction?",
        "Estimate a two-dimensional location from seventeen unordered, noisy sensor readings. "
        "Some nodes report outliers and their identities are unknown. Choose how to center "
        "the readings and combine the remaining evidence.",
        "Simulated sensor clusters with independent Gaussian errors and occasional large outliers.",
        "A larger proportion of nodes malfunction with a shared directional bias.",
        "rmse",
        {"anchor": ("origin", "mean", "median", "trimmed"), "weights": ("uniform", "learned")},
    ),
    Task(
        "duplicate",
        "transfer",
        "sets",
        "How can a batch inspector detect repeated samples without record IDs?",
        "Each unordered batch holds ten noisy six-dimensional signatures. Predict whether "
        "two records came from the same source. No labels identify individual matching pairs.",
        "Simulated Gaussian signatures with measurement error. Positive batches contain a repeated latent source.",
        "A shared batch offset changes the absolute values of every signature.",
        "accuracy",
        {"relation": ("individual", "difference", "squared", "distance"), "pool": ("mean", "max")},
    ),
]


def _partition(x, y, stratify):
    def divide(rows, proportion, seed):
        return train_test_split(
            rows,
            test_size=proportion,
            random_state=seed,
            stratify=y[rows] if stratify else None,
        )

    train, extra = divide(np.arange(len(y)), 0.4, 719)
    val, test = divide(extra, 0.5, 387)
    return {"train": train, "val": val, "test": test}


@lru_cache(maxsize=3)
def _real(slug):
    if slug == "cultivar":
        x, y = datasets.load_wine(return_X_y=True)
    elif slug == "progression":
        x, y = datasets.load_diabetes(scaled=False, return_X_y=True)
    else:
        x, y = datasets.load_breast_cancer(return_X_y=True)
    split = _partition(x, y, slug != "progression")
    train = split["train"]
    x = (x - x[train].mean(0)) / x[train].std(0)
    if slug == "progression":
        y = (y - y[train].mean()) / y[train].std()
    return x, y, split


def _table(slug, rng, n, split, shift):
    if slug in ("cultivar", "progression", "panel-outage"):
        x, y, indices = _real(slug)
        x, y = x[indices[split]], y[indices[split]]
        if slug == "panel-outage":
            present = rng.random(x.shape) > 0.20
            if shift:
                failing = rng.random(len(x)) < 0.75
                block = rng.integers(3, size=len(x))
                present &= ~(failing[:, None] & (np.arange(30) // 10 == block[:, None]))
            x = np.stack((x * present, present), axis=-1)
        return x, y
    if slug == "load-coupling":
        x = rng.normal(size=(n, 16))
        if shift:
            x[:, :6] *= 1.7
        z = 1.6 * x[:, 0] * x[:, 1] - 1.4 * x[:, 2] * x[:, 3] + x[:, 4] * x[:, 5] + 0.7 * x[:, 6]
        return x, (z + rng.normal(0, 0.6, n)) > 0
    if slug == "material-grades":
        x = rng.normal(size=(n, 8))
        probabilities = [0.15, 0.25, 0.60] if shift else [0.60, 0.30, 0.10]
        grade = rng.choice(3, size=n, p=probabilities)
        coeff = np.random.default_rng(225).normal(size=(3, 8)) / 3
        y = x[:, 0] + (x * coeff[grade]).sum(1) + 0.5 * np.tanh(x[:, 2]) + rng.normal(0, 0.18, n)
        return np.column_stack((x, np.eye(3)[grade])), y
    raise ValueError(slug)


def _series(slug, rng, n, shift):
    if slug == "demand-cycle":
        t = np.arange(28)[None, :]
        phase = t * (np.pi / 4) + rng.uniform(0, 2 * np.pi, (n, 1))
        y = (
            rng.normal(size=(n, 1))
            + rng.uniform(0.4, 1.6, (n, 1)) * np.sin(phase)
            + rng.normal(0, 0.4, (n, 1)) * np.cos(2 * phase)
            + rng.normal(0, 0.04, (n, 1)) * t
            + rng.normal(0, 0.15, (n, 28))
        )
        return y[:, :24], y[:, 24:]
    if slug == "pulse-direction":
        x = rng.normal(0, 0.55, (n, 32))
        y = rng.integers(2, size=n)
        positions = rng.choice([0, 1, 2, 3, 23, 24, 25, 26], size=n) if shift else rng.integers(4, 23, n)
        waveform = np.array([0.5, 1.0, 0.5, -0.5, -1.0, -0.5])
        strength = rng.uniform(1.2, 2.4, (n, 1))
        x[np.arange(n)[:, None], positions[:, None] + np.arange(6)] += (
            strength * (2 * y[:, None] - 1) * waveform
        )
        return x, y
    if slug == "trend":
        t = np.arange(-15, 5)[None, :]
        gain = rng.uniform(1.3, 2.0, (n, 1)) if shift else rng.uniform(0.6, 1.3, (n, 1))
        level = rng.normal(0, 4.0 if shift else 1.0, (n, 1))
        phase = rng.uniform(0, 2 * np.pi, (n, 1))
        series = level + gain * (
            rng.normal(0, 0.09, (n, 1)) * t
            + 0.3 * np.sin(t * 0.45 + phase)
            + rng.normal(0, 0.08, (n, 20))
        )
        return series[:, :16], series[:, 16:]
    if slug == "irregular":
        volume = rng.exponential(0.7, (n, 12))
        age = np.cumsum(rng.exponential(1.8 if shift else 0.8, (n, 12)), axis=1)
        response = (0.7 * np.exp(-age / 1.5) + 0.3 * np.exp(-age / 5.0)) * volume
        return np.stack((volume, age), axis=2), response.sum(1) + rng.normal(0, 0.08, n)
    if slug == "lead-lag":
        source = rng.normal(size=(n, 27))
        lag = rng.integers(1, 4, (n, 1))
        idx = np.arange(24)[None, :]
        pair = np.stack((source[:, :24], np.take_along_axis(source, idx + lag, axis=1)), axis=2)
        y = rng.integers(2, size=n)
        pair = np.where(y[:, None, None] == 1, pair, pair[:, :, ::-1])
        gain = rng.uniform(0.3, 1.9, (n, 1, 2)) if shift else rng.uniform(0.8, 1.2, (n, 1, 2))
        offsets = rng.normal(0, 0.8 if shift else 0.12, (n, 1, 2))
        return gain * pair + offsets + rng.normal(0, 0.36, pair.shape), y
    raise ValueError(slug)


def _sets(slug, rng, n, shift):
    if slug == "batch-defect":
        x = rng.normal(size=(n, 12, 4))
        y = rng.integers(2, size=n)
        x[np.arange(n), rng.integers(12, size=n)] += y[:, None] * [2.7, -2.3, 2.1, 1.8]
        return x, y
    if slug == "freight":
        packages = rng.integers(9, 15, n) if shift else rng.integers(3, 9, n)
        present = rng.random((n, 14)).argsort(axis=1) < packages[:, None]
        x = rng.uniform(0, 1, (n, 14, 3))
        w, v, d = x.transpose(2, 0, 1)
        y = (present * (0.3 * w + 0.2 * v + w * d + 0.1 * d**2)).sum(1)
        return np.concatenate((x * present[..., None], present[..., None]), axis=-1), y + rng.normal(
            0, 0.04, n
        )
    if slug == "geometry":
        y = rng.integers(2, size=n)
        angle = rng.uniform(1.0, 2.4, (n, 1)) if shift else rng.uniform(-0.55, 0.55, (n, 1))
        x = rng.normal(size=(n, 24, 2))
        x[y == 1] *= [1.38, 0.30]
        a, b = x[:, :, 0], x[:, :, 1]
        c, s = np.cos(angle), np.sin(angle)
        rotated = np.stack((a * c - b * s, a * s + b * c), axis=-1)
        return rotated + rng.normal(0, 1.4 if shift else 0.4, (n, 1, 2)), y
    if slug == "contaminated":
        location = rng.normal(size=(n, 2))
        failed = rng.random((n, 17, 1)) < (0.27 if shift else 0.10)
        errors = rng.normal(0, 0.18, (n, 17, 2))
        bias = rng.normal(0, 2.0, (n, 1, 2)) if shift else 0.0
        noise = rng.normal(0, 2.0, (n, 17, 2)) + bias
        return location[:, None] + np.where(failed, noise, errors), location
    if slug == "duplicate":
        raw = rng.normal(size=(n, 10, 6))
        y = rng.integers(2, size=n)
        i = rng.integers(10, size=n)
        j = (i + rng.integers(1, 10, n)) % 10
        raw[np.arange(n), j] = np.where(y[:, None], raw[np.arange(n), i], raw[np.arange(n), j])
        offset = rng.normal(0, 1.0 if shift else 0.12, (n, 1, 6))
        return raw + offset + rng.normal(0, 0.12, raw.shape), y
    raise ValueError(slug)


def data(task, split, seed):
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    rng = np.random.default_rng(seed)
    n = 1536 if split == "train" else 512
    shift = task.suite == "transfer" and split == "test"
    if task.family == "tabular":
        x, y = _table(task.slug, rng, n, split, shift)
    elif task.family == "temporal":
        x, y = _series(task.slug, rng, n, shift)
    elif task.family == "sets":
        x, y = _sets(task.slug, rng, n, shift)
    else:
        raise ValueError(task.family)
    target = torch.float32 if task.metric == "rmse" else torch.long
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=target)


def _mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class _Cultivar(nn.Module):
    def __init__(self, block, width):
        super().__init__()
        h = int(width)
        self.hidden = nn.Linear(13, h)
        self.gate = nn.Linear(13, h) if block == "gated" else None
        self.head = nn.Linear(h, 3)

    def forward(self, x):
        h = torch.tanh(self.hidden(x))
        if self.gate is not None:
            h = h * self.gate(x).sigmoid()
        return self.head(h)


class _Progression(nn.Module):
    def __init__(self, body, activation, shortcut):
        super().__init__()
        if body == "additive":
            # Each of the ten variables gets four independent scalar nonlinearities.
            self.weight = nn.Parameter(torch.randn(10, 4) * 0.5)
            self.bias = nn.Parameter(torch.randn(10, 4) * 0.25)
            self.hidden = None
        else:
            self.hidden = nn.Linear(10, 40)
        self.act = {"relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}[activation]()
        self.head = nn.Linear(40, 1)
        self.direct = nn.Linear(10, 1, bias=False) if shortcut == "linear" else None

    def forward(self, x):
        if self.hidden is None:
            h = (x.unsqueeze(-1) * self.weight + self.bias).flatten(1)
        else:
            h = self.hidden(x)
        y = self.head(self.act(h))
        if self.direct is not None:
            y = y + self.direct(x)
        return y.squeeze(-1)


class _Panel(nn.Module):
    def __init__(self, missing, encoder):
        super().__init__()
        self.mode = missing
        if missing == "sentinel":
            self.token = nn.Parameter(torch.randn(30) * 0.1)
        if missing == "gated":
            self.gate = nn.Linear(30, 30)
        size = 60 if missing == "flags" else 30
        if encoder == "blocks":
            self.blocks = nn.ModuleList(nn.Linear(size // 3, 8) for _ in range(3))
            self.head = _mlp(24, 12, 2)
        else:
            self.blocks = None
            self.head = _mlp(size, 24, 2)

    def forward(self, x):
        x, valid = x.unbind(-1)
        if self.mode == "sentinel":
            x = x + (1 - valid) * self.token
        elif self.mode == "flags":
            x = torch.stack((x, valid), dim=-1).flatten(1)
        elif self.mode == "gated":
            x = x * torch.sigmoid(self.gate(valid))
        if self.blocks is not None:
            x = torch.cat([layer(v) for layer, v in zip(self.blocks, x.chunk(3, dim=1))], dim=1)
            x = torch.tanh(x)
        return self.head(x)


class _Coupling(nn.Module):
    def __init__(self, interactions, width):
        super().__init__()
        self.mode = interactions
        size = 16
        if self.mode == "products":
            self.register_buffer("pairs", torch.triu_indices(16, 16, 1))
            size += self.pairs.size(1)
        elif self.mode == "bilinear":
            self.project = nn.Linear(16, 32, bias=False)
            size += 16
        elif self.mode == "cross":
            self.project = nn.Linear(16, 16)
            size += 16
        self.head = _mlp(size, int(width), 2)

    def forward(self, x):
        if self.mode == "products":
            i, j = self.pairs
            x = torch.cat((x, x[:, i] * x[:, j]), dim=1)
        elif self.mode == "bilinear":
            u, v = self.project(x).chunk(2, dim=-1)
            x = torch.cat((x, u * v), dim=1)
        elif self.mode == "cross":
            x = torch.cat((x, x * self.project(x)), dim=1)
        return self.head(x)


class _Materials(nn.Module):
    def __init__(self, sharing, width):
        super().__init__()
        h = int(width)
        self.mode = sharing
        if sharing == "concatenate":
            self.head = _mlp(11, h, 1)
        elif sharing == "heads":
            self.head = _mlp(8, h, 3)
        else:
            self.experts = nn.ModuleList(_mlp(8, h, 1) for _ in range(3))
            if sharing == "soft-routing":
                self.router = nn.Linear(3, 3)

    def forward(self, x):
        if self.mode == "concatenate":
            return self.head(x).squeeze(-1)
        x, grade = x[:, :8], x[:, 8:]
        if self.mode == "heads":
            scores = self.head(x)
        else:
            scores = torch.cat([expert(x) for expert in self.experts], dim=1)
            if self.mode == "soft-routing":
                grade = self.router(grade).softmax(dim=1)
        return (scores * grade).sum(1)


class _Demand(nn.Module):
    def __init__(self, layout, output, width):
        super().__init__()
        self.by_phase = layout == "shared-phase"
        self.residual = output == "seasonal-residual"
        inputs, outputs = (3, 1) if self.by_phase else (24, 4)
        self.head = nn.Linear(inputs, outputs) if width == "linear" else _mlp(inputs, int(width), outputs)

    def forward(self, x):
        if self.by_phase:
            # Next four points align with the first four phases of each past cycle.
            phases = x.reshape(-1, 3, 8)[:, :, :4].transpose(1, 2)
            y = self.head(phases).squeeze(-1)
        else:
            y = self.head(x)
        return y + x[:, -8:-4] if self.residual else y


class _Pulse(nn.Module):
    def __init__(self, kernel, pool):
        super().__init__()
        k = int(kernel)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 12, k, padding=k // 2), nn.SiLU(), nn.Conv1d(12, 12, 3, padding=1), nn.SiLU()
        )
        self.pool = pool
        if pool == "attention":
            self.query = nn.Linear(12, 1)
        self.head = nn.Linear(12 * 32 if pool == "flatten" else 12, 2)

    def forward(self, x):
        h = self.conv(x.unsqueeze(1)).transpose(1, 2)
        if self.pool == "mean":
            z = h.mean(1)
        elif self.pool == "max":
            z = h.amax(1)
        elif self.pool == "attention":
            z = (self.query(h).softmax(dim=1) * h).sum(1)
        else:
            z = h.flatten(1)
        return self.head(z)


class _Trend(nn.Module):
    def __init__(self, coordinates, body):
        super().__init__()
        self.mode = coordinates
        size = 15 if coordinates == "increments" else 16
        self.head = nn.Linear(size, 4) if body == "linear" else _mlp(size, 24, 4)

    def forward(self, x):
        if self.mode == "last":
            return x[:, -1:] + self.head(x - x[:, -1:])
        if self.mode == "standardized":
            center = x.mean(1, keepdim=True)
            scale = x.std(1, keepdim=True).clamp_min(1e-5)
            return center + scale * self.head((x - center) / scale)
        if self.mode == "increments":
            return x[:, -1:] + self.head(x.diff(dim=1)).cumsum(dim=1)
        return self.head(x)


class _Runoff(nn.Module):
    def __init__(self, clock, response):
        super().__init__()
        self.clock, self.mode = clock, response
        if response == "decay":
            # Positive learned rates give multiple memories of the same event stream.
            self.rates = nn.Parameter(torch.linspace(-3.0, 1.0, 8))
            self.head = nn.Linear(8, 1)
        else:
            self.head = _mlp(24 if response == "joint" else 2, 24, 1)

    def forward(self, x):
        rain, age = x.unbind(-1)
        if self.clock == "log-age":
            age = age.log1p()
        elif self.clock == "index":
            age = torch.arange(x.size(1), device=x.device, dtype=x.dtype).expand_as(rain)
        if self.mode == "decay":
            weights = torch.exp(-age.unsqueeze(-1) * self.rates.exp())
            y = self.head((weights * rain.unsqueeze(-1)).sum(1))
        else:
            inputs = torch.stack((rain, age), dim=-1)
            y = self.head(inputs.flatten(1)) if self.mode == "joint" else self.head(inputs).sum(1)
        return y.squeeze(-1)


class _LeadLag(nn.Module):
    def __init__(self, comparison, scale):
        super().__init__()
        self.mode = comparison
        self.center = scale == "per-channel"
        if comparison == "convolution":
            self.body = nn.Sequential(nn.Conv1d(2, 16, 6), nn.SiLU(), nn.AdaptiveAvgPool1d(1))
        size = {"flat": 48, "convolution": 16, "correlation": 10, "contrast": 5}[comparison]
        self.head = _mlp(size, 16, 2)

    def forward(self, x):
        if self.center:
            x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-5)
        if self.mode == "flat":
            h = x.flatten(1)
        elif self.mode == "convolution":
            h = self.body(x.transpose(1, 2)).flatten(1)
        else:
            # Both possible lead directions use exactly the same range of delays.
            pairs = torch.stack([(x[:, :-k] * x[:, k:].flip(-1)).mean(1) for k in range(1, 6)], 1)
            h = pairs.flatten(1) if self.mode == "correlation" else pairs[:, :, 0] - pairs[:, :, 1]
        return self.head(h)


class _Defect(nn.Module):
    def __init__(self, pool, projection):
        super().__init__()
        self.mode = pool
        self.embed = nn.Linear(4, 16) if projection == "shallow" else _mlp(4, 16, 16)
        if pool == "attention":
            self.query = nn.Linear(16, 1)
        self.head = _mlp(16, 12, 2)

    def forward(self, x):
        h = nn.functional.silu(self.embed(x))
        if self.mode == "max":
            summary = h.amax(1)
        elif self.mode == "attention":
            summary = (self.query(h).softmax(1) * h).sum(1)
        elif self.mode == "logmeanexp":
            summary = h.logsumexp(1) - np.log(h.size(1))
        else:
            summary = h.mean(1)
        return self.head(summary)


class _Freight(nn.Module):
    def __init__(self, aggregation, width):
        super().__init__()
        self.mode = aggregation
        h = int(width)
        if aggregation == "additive":
            self.embed = _mlp(3, h, 1)
        else:
            self.embed = nn.Sequential(nn.Linear(3, h), nn.SiLU())
            self.head = _mlp(h + int(aggregation == "mean-count"), h, 1)

    def forward(self, x):
        valid = x[:, :, 3:]
        total = (self.embed(x[:, :, :3]) * valid).sum(1)
        if self.mode == "additive":
            return total.squeeze(-1)
        if self.mode != "sum":
            count = valid.sum(1)
            total = total / count.clamp_min(1.0)
            if self.mode == "mean-count":
                total = torch.cat((total, count), dim=1)
        return self.head(total).squeeze(-1)


class _Geometry(nn.Module):
    def __init__(self, coordinates, summary):
        super().__init__()
        self.coordinates, self.summary = coordinates, summary
        dim = {"raw": 2, "centered": 2, "radius": 1, "quadratic": 5}[coordinates]
        self.embed = nn.Sequential(nn.Linear(dim, 16), nn.SiLU())
        self.head = _mlp(16 if summary == "mean" else 32, 16, 2)

    def forward(self, x):
        if self.coordinates != "raw":
            x = x - x.mean(1, keepdim=True)
        if self.coordinates == "radius":
            x = x.norm(dim=-1, keepdim=True)
        elif self.coordinates == "quadratic":
            x = torch.cat((x, x.square(), x.prod(dim=-1, keepdim=True)), dim=-1)
        h = self.embed(x)
        if self.summary == "extrema":
            return self.head(torch.cat((h.amin(1), h.amax(1)), dim=-1))
        return self.head(h.mean(1))


class _Position(nn.Module):
    def __init__(self, anchor, weights):
        super().__init__()
        self.anchor, self.weights = anchor, weights
        self.message = _mlp(2, 16, 2)
        if weights == "learned":
            self.gate = _mlp(2, 8, 1)

    def forward(self, x):
        center = torch.zeros_like(x[:, :1])
        if self.anchor == "mean":
            center = x.mean(1, keepdim=True)
        elif self.anchor == "median":
            center = x.median(1, keepdim=True).values
        elif self.anchor == "trimmed":
            center = x.sort(1).values[:, 3:-3].mean(1, keepdim=True)
        h = self.message(x - center)
        if self.weights == "learned":
            h = (h * self.gate(x - center).softmax(1)).sum(1)
        else:
            h = h.mean(1)
        return h + center.squeeze(1)


class _Duplicate(nn.Module):
    def __init__(self, relation, pool):
        super().__init__()
        self.relation, self.pool = relation, pool
        self.register_buffer("pairs", torch.triu_indices(10, 10, 1))
        self.embed = _mlp(1 if relation == "distance" else 6, 12, 12)
        self.head = _mlp(12, 12, 2)

    def forward(self, x):
        if self.relation != "individual":
            i, j = self.pairs
            diff = x[:, i] - x[:, j]
            if self.relation == "difference":
                x = diff.abs()
            elif self.relation == "squared":
                x = diff.square()
            else:
                x = diff.norm(dim=-1, keepdim=True)
        h = self.embed(x)
        return self.head(h.mean(1) if self.pool == "mean" else h.amax(1))


_BUILDERS = {
    "cultivar": _Cultivar,
    "progression": _Progression,
    "panel-outage": _Panel,
    "load-coupling": _Coupling,
    "material-grades": _Materials,
    "demand-cycle": _Demand,
    "pulse-direction": _Pulse,
    "trend": _Trend,
    "irregular": _Runoff,
    "lead-lag": _LeadLag,
    "batch-defect": _Defect,
    "freight": _Freight,
    "geometry": _Geometry,
    "contaminated": _Position,
    "duplicate": _Duplicate,
}


def build(task, config):
    return _BUILDERS[task.slug](**config)
