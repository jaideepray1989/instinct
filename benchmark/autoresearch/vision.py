"""Small image architecture searches with disjoint digit splits and procedural scenes."""

from functools import lru_cache

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from .spec import Task

_DIGITS = "UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions."
_PUBLIC = "Public held-out scans from the same population."
_WIDTHS = ("16", "12", "8")

TASKS = [
    Task(
        "digit-pooling",
        "search",
        "vision",
        "How small can a digit CNN be while preserving accuracy?",
        "Read a centered 8×8 gray scan as one of ten digits. Choose channel width, the first "
        "downsampling operator and the number of spatial bins kept by the final classifier. "
        "Keep both convolutional stages.",
        _DIGITS,
        _PUBLIC,
        "accuracy",
        {"width": _WIDTHS, "pool": ("max", "mean"), "bins": ("4", "2")},
        track="perf",
    ),
    Task(
        "patch-positions",
        "search",
        "vision",
        "How should an attention model encode tiny handwriting patches?",
        "A digit reader sees sixteen patches of an 8×8 image. Choose whether neighboring patches "
        "overlap and whether to learn positional embeddings, then pool the contextual features. "
        "Keep one attention layer with two heads and predict all ten classes.",
        _DIGITS,
        _PUBLIC,
        "nll",
        {
            "patches": ("disjoint", "overlap"),
            "positions": ("none", "learned"),
            "readout": ("mean", "max"),
        },
    ),
    Task(
        "scan-pairs",
        "search",
        "vision",
        "How should two scans be compared to verify a digit match?",
        "Given two distinct handwritten scans, decide whether they represent the same digit. "
        "Choose the depth of the image encoders, whether they share weights and how to compare "
        "their embeddings. The training objective uses only binary pair labels.",
        _DIGITS + " Balanced same-digit and different-digit pairs within each split.",
        "Public pairs from held-out scans. No training image can appear in an evaluation pair.",
        "accuracy",
        {
            "encoder": ("linear", "mlp"),
            "weights": ("shared", "separate"),
            "comparison": ("absolute", "product", "concatenate"),
        },
    ),
    Task(
        "thumbnail",
        "search",
        "vision",
        "How can a compact decoder restore an 8×8 scan from 16 pixels?",
        "A scanner transmits the mean intensity in each nonoverlapping 2×2 block. Choose an "
        "upsampling rule, a convolution width and whether the network predicts an image or "
        "a correction to the upsampled thumbnail. Reconstruct all 64 intensities.",
        _DIGITS + " The input is a 4×4 block average.",
        _PUBLIC,
        "rmse",
        {"width": _WIDTHS, "upsample": ("bilinear", "nearest"), "path": ("residual", "direct")},
        track="perf",
    ),
    Task(
        "canvas",
        "transfer",
        "vision",
        "Can a digit reader handle shifts beyond the training crop?",
        "An 8×8 digit appears near the middle of a 12×12 canvas. Choose how the CNN reduces "
        "resolution, handles boundaries and aggregates spatial features. Predict the digit "
        "without test-time alignment or cropping.",
        _DIGITS + " Place each intact scan on a blank canvas at a random offset.",
        "Test images reach the canvas boundary. Training and validation leave a margin.",
        "accuracy",
        {
            "reduction": ("stride", "pool"),
            "padding": ("zeros", "reflect"),
            "readout": ("flatten", "quadrants"),
        },
    ),
    Task(
        "exposure",
        "transfer",
        "vision",
        "How should a digit MLP respond to a change in scanner exposure?",
        "A fully connected reader classifies 8×8 grayscale digits. Each scan has its own "
        "unknown gain and offset plus light sensor noise. Choose the input normalization, "
        "activation and hidden width without access to calibration images.",
        _DIGITS + " Simulated affine intensity response and Gaussian read noise.",
        "Test scans have lower gain and a brighter background than development scans.",
        "nll",
        {
            "normalization": ("none", "center", "standardize"),
            "activation": ("relu", "gelu"),
            "width": ("32", "16"),
        },
    ),
    Task(
        "ink-tint",
        "transfer",
        "vision",
        "Will a digit classifier work when ink colors change?",
        "In a collection of RGB scans, ink tint correlates with the digit class. The deployment "
        "palette can change while the shape remains informative. Choose how to handle color, "
        "the type of encoder and its width. Predict all ten digits.",
        _DIGITS + " Simulate two opposing ink tints correlated with digit parity.",
        "The dominant relationship between tint and digit parity reverses in the test collection.",
        "accuracy",
        {"colors": ("rgb", "gray"), "encoder": ("mlp", "cnn"), "width": ("16", "8")},
    ),
    Task(
        "sensor-gap",
        "transfer",
        "vision",
        "Which spatial context helps fill wider sensor gaps?",
        "A digit sensor loses a strip of rows or columns. Missing pixels read zero, and the "
        "sensor supplies a validity mask. Choose whether the CNN sees the mask, how far it "
        "looks for context and its width. Copy observed pixels exactly and score the whole image.",
        _DIGITS + " Randomly remove a horizontal or vertical strip inside the scan.",
        "The missing strip widens at test time. Its location and orientation remain unknown in advance.",
        "rmse",
        {"mask": ("implicit", "explicit"), "dilation": ("1", "2"), "width": ("8", "16")},
    ),
    Task(
        "grain",
        "transfer",
        "vision",
        "Can a small image denoiser handle stronger sensor noise?",
        "Restore clean digit intensities from noisy grayscale scans. Choose how many local "
        "features to retain, how much spatial context to use and whether to predict the clean "
        "image or correct the observed intensities. Score all pixels without clipping predictions.",
        _DIGITS + " Independent Gaussian sensor noise followed by saturation to the unit interval.",
        "Held-out scans have higher noise variance than any development scan.",
        "rmse",
        {"width": _WIDTHS, "kernel": ("3", "1"), "path": ("direct", "residual")},
        track="perf",
    ),
    Task(
        "fabric",
        "transfer",
        "vision",
        "How should a CNN recognize the direction of a finer weave?",
        "Classify the wave direction in a noisy 12×12 sinusoidal texture into four orientations. "
        "Phase, spacing and contrast vary. Choose filter size, nonlinearity and how to aggregate "
        "spatial responses before a linear classifier.",
        "Simulated gratings with four equally likely orientations and additive Gaussian noise.",
        "Test gratings have shorter wavelengths than those used during development.",
        "nll",
        {"kernel": ("3", "5"), "activation": ("relu", "gelu"), "statistics": ("mean", "energy")},
    ),
    Task(
        "beacon",
        "transfer",
        "vision",
        "How can a camera localize a light beyond the central calibration area?",
        "Estimate the two continuous coordinates of a single bright spot on a noisy 10×10 "
        "sensor. Choose how a CNN sees position, its receptive field and whether to predict "
        "coordinates directly or read them from a learned heatmap. Each axis spans −1 to 1.",
        "Simulated Gaussian light source with random width, brightness and read noise.",
        "The test source moves into an outer band absent from the central development region.",
        "rmse",
        {"coordinates": ("none", "xy"), "kernel": ("3", "1"), "head": ("linear", "heatmap")},
    ),
    Task(
        "particle-count",
        "transfer",
        "vision",
        "How can a particle counter generalize to denser fields?",
        "Count bright particles in noisy 12×12 microscopy frames. Only the frame count is "
        "supervised. A CNN reduces local responses to one vector before linear regression. "
        "Choose its depth, activation and spatial reduction.",
        "Simulated intensity fields with jittered point sources on distinct grid sites.",
        "Test frames contain more particles than any training or validation frame.",
        "rmse",
        {"pool": ("max", "mean"), "depth": ("1", "2"), "activation": ("relu", "silu")},
    ),
    Task(
        "rotated-stamps",
        "transfer",
        "vision",
        "Which encoder recognizes stamps inserted at new angles?",
        "Recognize four distinct stamp designs in noisy images. Each design retains its "
        "identity under rotation. Choose an encoder, its width and a fixed set of rotated views "
        "over which to average logits. Use the same views during training and evaluation.",
        "Simulated binary stamp templates with randomized translation, ink density and sensor noise.",
        "The inspection device presents previously upright stamps at nonzero quarter turns.",
        "accuracy",
        {"views": ("1", "2", "4"), "encoder": ("mlp", "cnn"), "width": ("16", "8")},
    ),
    Task(
        "marker-order",
        "transfer",
        "vision",
        "Can a reader compare markers on different scan lines?",
        "Each of two image channels shows one bright marker. Predict whether the first marker "
        "is left of the second. Choose how to encode the two channels, retain spatial detail "
        "and combine their descriptors. No coordinate annotations are available.",
        "Simulated marker pairs with distinct columns, independent intensities and read noise.",
        "Markers share a row during development and occupy different rows during testing.",
        "accuracy",
        {
            "weights": ("shared", "separate"),
            "readout": ("flatten", "columns"),
            "comparison": ("concatenate", "difference"),
        },
    ),
    Task(
        "disk-mask",
        "transfer",
        "vision",
        "How compact can a model be when filling larger circular outlines?",
        "An inspection camera captures the noisy outline of a circular part. Predict a soft "
        "foreground mask for the entire disk, including its interior. Choose channel width, "
        "activation and dilation in a fully convolutional network at native resolution.",
        "Simulated 12×12 circular outlines with continuous centers and pixelwise filled-disk targets.",
        "Test parts have larger radii and wider empty interiors than those seen in development.",
        "rmse",
        {"width": _WIDTHS, "activation": ("relu", "silu"), "dilation": ("1", "2")},
        track="perf",
    ),
]


@lru_cache(maxsize=1)
def _digit_splits():
    """Partition original rows before pairing, augmenting or corrupting any image."""
    images, labels = load_digits(return_X_y=True)
    images = images.reshape(-1, 1, 8, 8).astype(np.float32) / 16
    train, rest = train_test_split(
        np.arange(len(images)), train_size=999, random_state=417, stratify=labels
    )
    val, test = train_test_split(rest, test_size=399, random_state=418, stratify=labels[rest])
    return {
        s: (images[idx], labels[idx]) for s, idx in zip(("train", "val", "test"), (train, val, test))
    }


def _scans(slug, split, rng):
    scans, targets = _digit_splits()[split]
    order = rng.permutation(len(scans))
    x, y = scans[order], targets[order]
    n = len(x)
    shape = (n, 1, 1, 1)
    test = split == "test"
    if slug in ("digit-pooling", "patch-positions"):
        return x, y
    if slug == "scan-pairs":
        # Two pairs per anchor. Sample a distinct positive and a different-class negative.
        left = np.repeat(np.arange(n), 2)
        right = np.empty(2 * n, dtype=int)
        for c in range(10):
            members = np.flatnonzero(y == c)
            right[2 * members] = np.roll(members, 1)
            right[2 * members + 1] = rng.choice(np.flatnonzero(y != c), len(members))
        shuffle = rng.permutation(len(left))
        pairs = np.concatenate([x[left], x[right]], axis=1)
        return pairs[shuffle], (y[left] == y[right])[shuffle]
    if slug == "thumbnail":
        return x.reshape(n, 1, 4, 2, 4, 2).mean(axis=(3, 5)), x.reshape(n, -1)
    if slug == "canvas":
        positions = np.array(
            [(i, j) for i in range(5) for j in range(5) if (i in (0, 4) or j in (0, 4)) == test]
        )
        canvas = np.zeros((n, 1, 12, 12), dtype=x.dtype)
        for row, (i, j) in enumerate(rng.choice(positions, n)):
            canvas[row, :, i : i + 8, j : j + 8] = x[row]
        return canvas, y
    if slug == "exposure":
        gain = rng.uniform(0.25, 0.50, shape) if test else rng.uniform(0.70, 1.10, shape)
        bias = rng.uniform(0.34, 0.48, shape) if test else rng.uniform(0, 0.12, shape)
        return gain * x + bias + rng.normal(0, 0.03, x.shape), y
    if slug == "ink-tint":
        sign = np.where(rng.random(n) < 0.95, 1, -1) * (2 * (y % 2) - 1)
        if test:
            sign *= -1
        contrast = rng.uniform(0.45, 0.8, shape) * sign.reshape(shape)
        return x * (1 + contrast * np.array([1, 0, -1])[None, :, None, None]), y
    if slug == "sensor-gap":
        mask = np.ones_like(x)
        width = 2 if test else 1
        for row, start in enumerate(rng.integers(1, 8 - width, n)):
            if rng.integers(2):
                mask[row, :, start : start + width, :] = 0
            else:
                mask[row, :, :, start : start + width] = 0
        return np.concatenate([x * mask, mask], axis=1), x.reshape(n, -1)
    if slug == "grain":
        sigma = rng.uniform(0.22, 0.32, shape) if test else rng.uniform(0.07, 0.17, shape)
        return np.clip(x + sigma * rng.normal(size=x.shape), 0, 1), x.reshape(n, -1)
    raise ValueError(slug)


def _scenes(slug, split, rng):
    n = 1280 if split == "train" else 448
    test = split == "test"
    shape = (n, 1, 1)
    side = 10 if slug in ("marker-order", "beacon") else 12
    yy, xx = np.indices((side, side))

    def noise(sd):
        return rng.normal(0, sd, (n, side, side))

    def radius(cx, cy):
        return (xx - cx) ** 2 + (yy - cy) ** 2

    if slug == "fabric":
        labels = rng.integers(0, 4, n)
        theta = labels.reshape(shape) * np.pi / 4
        phase = rng.uniform(0, 2 * np.pi, shape)
        period = rng.uniform(3.2, 4.4, shape) if test else rng.uniform(5, 8, shape)
        angle = 2 * np.pi * (xx * np.cos(theta) + yy * np.sin(theta)) / period
        image = rng.uniform(0.5, 1, shape) * np.cos(angle + phase) + noise(0.72)
        return image[:, None], labels
    if slug == "beacon":
        centers = rng.uniform(-0.5, 0.5, (n, 2))
        if test:
            axis = rng.integers(0, 2, n)
            centers[np.arange(n), axis] = rng.choice([-1, 1], n) * rng.uniform(0.58, 0.86, n)
        cx, cy = ((centers + 1) * (side - 1) / 2).T
        spread = rng.uniform(0.6, 1.1, shape)
        spot = np.exp(-radius(cx.reshape(shape), cy.reshape(shape)) / (2 * spread**2))
        return (rng.uniform(0.8, 1.3, shape) * spot + noise(0.06))[:, None], centers
    if slug == "particle-count":
        counts = rng.integers(6, 9, n) if test else rng.integers(1, 6, n)
        sites = np.argsort(rng.random((n, 16)), axis=1)
        image = noise(0.04)
        for i in range(counts.max()):
            x = 1 + 3 * (sites[:, i] % 4).reshape(shape) + rng.uniform(-0.3, 0.3, shape)
            y = 1 + 3 * (sites[:, i] // 4).reshape(shape) + rng.uniform(-0.3, 0.3, shape)
            image += (counts > i).reshape(shape) * np.exp(-radius(x, y) / 0.7)
        return image[:, None], counts
    if slug == "rotated-stamps":
        prototypes = np.array(
            [
                [[int(bit) for bit in row] for row in pattern.split()]
                for pattern in (
                    "10000 10000 10000 10000 11111",
                    "11111 00100 00100 00100 00100",
                    "11111 10000 11110 10000 10000",
                    "10001 10001 10001 10001 11111",
                )
            ]
        )
        labels = rng.integers(0, len(prototypes), n)
        stamps = rng.normal(0, 0.1, (n, 8, 8))
        for row, (i, j) in enumerate(rng.integers(0, 4, (n, 2))):
            patch = np.rot90(prototypes[labels[row]], rng.integers(1, 4) if test else 0)
            stamps[row, i : i + 5, j : j + 5] += patch * rng.uniform(0.6, 1.2)
        return stamps[:, None], labels
    if slug == "marker-order":
        # Random nonzero cyclic offsets give distinct columns with no left/right preference.
        a, b = rng.integers(0, 8, (2, n, 1, 1))
        c = (a + rng.integers(1, 8, shape)) % 8
        d = (b + rng.integers(1, 8, shape)) % 8 if test else b

        def mark(x, y):
            return rng.uniform(0.6, 1.3, shape) * np.exp(-radius(x + 1, y + 1)) + noise(0.08)

        return np.stack([mark(a, b), mark(c, d)], axis=1), (a < c).reshape(n)
    if slug == "disk-mask":
        r = rng.uniform(3.5, 4.4, shape) if test else rng.uniform(1.5, 3, shape)
        cx, cy = rng.uniform(4.5, 6.5, (2, n, 1, 1))
        distance = np.sqrt(radius(cx, cy))
        image = np.exp(-((distance - r) ** 2) / 0.36) + noise(0.06)
        return image[:, None], (distance <= r).reshape(n, -1)
    raise ValueError(slug)


def data(task, split, seed):
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    generator = (
        _scenes
        if task.slug
        in {"fabric", "beacon", "particle-count", "rotated-stamps", "marker-order", "disk-mask"}
        else _scans
    )
    x, y = generator(task.slug, split, np.random.default_rng(seed))
    dtype = torch.float32 if task.metric == "rmse" else torch.long
    return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=dtype)


class _Patches(nn.Module):
    def __init__(self, config):
        super().__init__()
        overlap = config["patches"] == "overlap"
        self.embed = nn.Conv2d(1, 16, 4 if overlap else 2, stride=2, padding=int(overlap))
        self.positions = (
            nn.Parameter(torch.randn(1, 16, 16) * 0.1) if config["positions"] == "learned" else None
        )
        self.attend = nn.MultiheadAttention(16, 2, batch_first=True)
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 10)
        self.average = config["readout"] == "mean"

    def forward(self, x):
        h = self.embed(x).flatten(2).transpose(1, 2)
        if self.positions is not None:
            h = h + self.positions
        q = self.norm(h)
        h = h + self.attend(q, q, q, need_weights=False)[0]
        return self.head(h.mean(1) if self.average else h.amax(1))


class _Pair(nn.Module):
    def __init__(self, slug, config):
        super().__init__()

        def encoder():
            if slug == "scan-pairs":
                if config["encoder"] == "linear":
                    return nn.Sequential(nn.Flatten(), nn.Linear(64, 16))
                return nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16))
            pooling = nn.AdaptiveAvgPool2d((1, 10)) if config["readout"] == "columns" else nn.Identity()
            return nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), pooling, nn.Flatten())

        self.left = encoder()
        self.right = encoder() if config["weights"] == "separate" else None
        self.comparison = config["comparison"]
        size = 16 if slug == "scan-pairs" else (40 if config["readout"] == "columns" else 400)
        self.head = nn.Sequential(
            nn.Linear(size * (2 if self.comparison == "concatenate" else 1), 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        a = self.left(x[:, :1])
        b = (self.left if self.right is None else self.right)(x[:, 1:])
        if self.comparison == "concatenate":
            return self.head(torch.cat((a, b), dim=1))
        if self.comparison == "absolute":
            return self.head((a - b).abs())
        if self.comparison == "product":
            return self.head(a * b)
        return self.head(a - b)


class _Pixels(nn.Module):
    """Native-resolution output heads, one value per reconstructed pixel."""

    def __init__(self, slug, config, width):
        super().__init__()
        self.slug = slug
        self.upsample = config.get("upsample")
        self.residual = config.get("path") == "residual"
        self.explicit = config.get("mask") == "explicit"
        kernel = int(config.get("kernel", "3"))
        dilation = int(config.get("dilation", "1"))
        act = nn.SiLU if config.get("activation") == "silu" else nn.ReLU
        self.net = nn.Sequential(
            nn.Conv2d(2 if self.explicit else 1, width, kernel, padding=kernel // 2),
            act(),
            nn.Conv2d(width, width, kernel, padding=dilation * (kernel // 2), dilation=dilation),
            act(),
            nn.Conv2d(width, 1, 1),
        )

    def forward(self, x):
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode=self.upsample)
        prediction = self.net(x if self.explicit else x[:, :1])
        if self.slug == "sensor-gap":
            prediction = x[:, :1] + (1 - x[:, 1:]) * prediction
        elif self.slug == "disk-mask":
            prediction = prediction.sigmoid()
        elif self.residual:
            prediction = prediction + x
        return prediction.flatten(1)


class _Exposure(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.mode = config["normalization"]
        act = nn.ReLU if config["activation"] == "relu" else nn.GELU
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64, width), act(), nn.Linear(width, 10))

    def forward(self, x):
        if self.mode != "none":
            x = x - x.mean(dim=(2, 3), keepdim=True)
            if self.mode == "standardize":
                x = x / (x.square().mean(dim=(2, 3), keepdim=True) + 1e-5).sqrt()
        return self.classifier(x)


class _Classifier(nn.Module):
    def __init__(self, config, width, classes):
        super().__init__()
        self.gray = config.get("colors") == "gray"
        self.views = int(config.get("views", "1"))
        channels = 3 if config.get("colors") == "rgb" else 1
        if config["encoder"] == "cnn":
            self.net = nn.Sequential(
                nn.Conv2d(channels, width, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(width * 16, classes),
            )
        else:
            self.net = nn.Sequential(
                nn.Flatten(), nn.Linear(64 * channels, width), nn.ReLU(), nn.Linear(width, classes)
            )

    def forward(self, x):
        if self.gray:
            x = x.mean(1, keepdim=True)
        if self.views == 1:
            return self.net(x)
        views = torch.cat([x.rot90(k, (2, 3)) for k in range(0, 4, 4 // self.views)])
        return self.net(views).reshape(self.views, len(x), -1).mean(0)


class _Beacon(nn.Module):
    def __init__(self, config):
        super().__init__()
        y, x = torch.meshgrid(torch.linspace(-1, 1, 10), torch.linspace(-1, 1, 10), indexing="ij")
        self.register_buffer("grid", torch.stack([x, y]))
        self.coordinates = config["coordinates"] == "xy"
        kernel = int(config["kernel"])
        self.score = nn.Sequential(
            nn.Conv2d(3 if self.coordinates else 1, 8, kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.Conv2d(8, 1, 1),
            nn.Flatten(),
        )
        self.head = nn.Linear(100, 2) if config["head"] == "linear" else None

    def forward(self, x):
        if self.coordinates:
            x = torch.cat([x, self.grid.expand(len(x), -1, -1, -1)], 1)
        scores = self.score(x)
        if self.head is None:
            return scores.softmax(1) @ self.grid.flatten(1).T
        return self.head(scores)


class _Texture(nn.Module):
    def __init__(self, config):
        super().__init__()
        kernel = int(config["kernel"])
        act = nn.ReLU if config["activation"] == "relu" else nn.GELU
        self.encoder = nn.Sequential(nn.Conv2d(1, 12, kernel), act())
        self.energy = config["statistics"] == "energy"
        self.head = nn.Linear(12, 4)

    def forward(self, x):
        response = self.encoder(x)
        if self.energy:
            response = response.square()
        return self.head(response.mean((2, 3)))


def build(task, config):
    slug = task.slug
    width = int(config.get("width", "8"))
    if slug == "digit-pooling":
        pool = nn.MaxPool2d if config["pool"] == "max" else nn.AvgPool2d
        bins = int(config["bins"])
        return nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.ReLU(),
            pool(2),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(bins),
            nn.Flatten(),
            nn.Linear(width * bins**2, 10),
        )
    if slug == "patch-positions":
        return _Patches(config)
    if slug in ("scan-pairs", "marker-order"):
        return _Pair(slug, config)
    if slug in ("thumbnail", "sensor-gap", "grain", "disk-mask"):
        return _Pixels(slug, config, width)
    if slug == "canvas":
        stride = config["reduction"] == "stride"
        flat = config["readout"] == "flatten"
        return nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2 if stride else 1, padding=1, padding_mode=config["padding"]),
            nn.ReLU(),
            nn.Identity() if stride else nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1, padding_mode=config["padding"]),
            nn.ReLU(),
            nn.Identity() if flat else nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(576 if flat else 64, 10),
        )
    if slug == "exposure":
        return _Exposure(config, width)
    if slug in ("ink-tint", "rotated-stamps"):
        return _Classifier(config, width, 10 if slug == "ink-tint" else 4)
    if slug == "fabric":
        return _Texture(config)
    if slug == "beacon":
        return _Beacon(config)
    if slug == "particle-count":
        pool = nn.AdaptiveAvgPool2d if config["pool"] == "mean" else nn.AdaptiveMaxPool2d
        act = nn.ReLU if config["activation"] == "relu" else nn.SiLU
        layers = []
        for i in range(int(config["depth"])):
            layers.extend([nn.Conv2d(1 if i == 0 else 8, 8, 3, padding=1), act()])
        return nn.Sequential(*layers, pool(1), nn.Flatten(), nn.Linear(8, 1), nn.Flatten(0))
    raise ValueError(slug)
