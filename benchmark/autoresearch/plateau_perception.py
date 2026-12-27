"""Transfer under changes to optics, measurement conditions and request populations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .spec import Task
from .vision import _digit_splits


def _image(slug, title, problem, source, shift, classes=False, compact=False):
    if classes:
        choices = {
            "view": ("raw", "centered", "detail"),
            "width": ("8", "4", "12"),
            "kernel": ("3", "5"),
            "bins": ("2", "1", "4"),
            "reduction": ("mean", "peak"),
        }
    else:
        choices = {
            "view": ("raw", "detail", "smooth"),
            "width": ("12", "4", "8"),
            "kernel": ("3", "1"),
            "spacing": ("1", "2"),
            "mixing": ("dense", "separable"),
            "head": ("linear", "pixel-skip"),
        }
    return Task(
        slug,
        "plateau",
        "vision",
        title,
        problem,
        source,
        shift,
        "nll" if classes else "rmse",
        choices,
        track="perf" if compact else "quality",
        steps=72,
        lr=0.007,
    )


def _choice(
    slug, title, problem, source, shift, features, metric="ndcg@10", compact=False
):
    choices = {
        "features": ("raw", *features),
        "width": ("32", "16", "8"),
        "interaction": ("plain", "cross", "gate"),
        "depth": ("2", "1"),
        "activation": ("relu", "silu"),
    }
    return Task(
        slug,
        "plateau",
        "dnn",
        title,
        problem,
        "Simulated observations. " + source,
        shift,
        metric,
        choices,
        track="perf" if compact else "quality",
        steps=96,
        lr=0.006,
    )


_DIGITS = "UCI optical digits via scikit-learn, split by scan before transformation. "
_SLATE = " Score all twelve candidates with one shared neural network."

TASKS = [
    _image(
        "slanted-writing",
        "Which spatial features survive a change in handwriting slant?",
        "Read a single 8×8 greyscale digit from ten classes. Individual lines lean at different "
        "angles, and resampling softens the strokes. Choose input contrast, initial receptive "
        "field and which spatial responses to keep, without deskewing at inference.",
        _DIGITS
        + "Row-dependent horizontal displacement with linear interpolation and read noise.",
        "A different writing population has a stronger lean in the opposite direction.",
        classes=True,
    ),
    _image(
        "optical-flow",
        "Can a small camera recover motion in poor light?",
        "Two successive monochrome frames show the same textured belt moving one pixel. "
        "Classify the direction as left, right, up or down. Independent read noise and "
        "exposure fluctuations obscure local correspondences. Use both frames at native resolution.",
        "Synthetic moving random texture with a cropped border and independent sensor noise.",
        "Shorter exposure increases noise and between-frame contrast variation.",
        classes=True,
    ),
    _image(
        "scanner-bands",
        "How should two scanners with independent banding errors be fused?",
        "Two aligned instruments observe the same handwritten glyph. Unstable amplifier offsets "
        "form horizontal bands in the first scan and vertical bands in the second. "
        "Recover a single 8×8 greyscale image. Score all pixels against the original intensities.",
        _DIGITS
        + "Paired row and column offset fields, independent read noise and saturation.",
        "The second instrument develops substantially stronger vertical banding.",
    ),
    _image(
        "film-pits",
        "Which features separate small surface pits from uneven illumination?",
        "A line scanner records an 8×8 intensity map. Dark pits sit on a sloping background "
        "with unknown gain. Estimate a continuous depth map at the original resolution. "
        "No reference scan of the intact surface is available.",
        "Simulated shallow Gaussian depressions, planar illumination, random gain and read noise.",
        "Steeper lighting gradients and slightly broader defects change spatial frequency content.",
    ),
    _image(
        "dye-unmixing",
        "How compact can a two-dye microscopy decoder be?",
        "Two fluorescent dyes overlap spatially. A three-channel camera measures different "
        "mixtures of both. Estimate the concentration map of the first dye on an 8×8 grid. "
        "Preserve a learned spatial decoder and all three input channels.",
        "Simulated overlapping emitters, fixed cross-channel mixing, read noise and clipping.",
        "The interfering dye becomes brighter and its distribution overlaps more strongly.",
        compact=True,
    ),
    _choice(
        "appointments",
        "Can a booking ranker transfer across midnight?",
        "Each appointment lists the customer's preferred hour, offered hour (both as fractions "
        "of a day), scheduling flexibility, provider rating and fee. Scheduling errors affect "
        "customers differently. Predict which appointment the customer books." + _SLATE,
        "Daily time preferences with heterogeneous tolerances and noisy choices.",
        "Night workers replace the daytime majority. More offers straddle the date boundary.",
        ("phase", "wrapped"),
    ),
    _choice(
        "seller-trust",
        "How should a recommender trade rating quality against sample size?",
        "Each shop exposes a positive-review fraction, review count in hundreds, shipping time "
        "and item quality. The fifth input is a shopper's aversion to uncertainty. Estimate "
        "which shop the shopper selects. Use no shop identities." + _SLATE,
        "Binomial reviews and sampled purchases with a risk-sensitive preference for reliable evidence.",
        "A marketplace expansion increases the fraction of sellers with very few reviews.",
        ("log-count", "shrinkage"),
        metric="nll",
    ),
    _choice(
        "ad-wearout",
        "When does another impression stop producing clicks?",
        "Predict a binary ad click from prior impressions in tens, days since the last view "
        "in weeks, audience affinity, creative quality and a susceptibility score. Repetition "
        "may improve recall or cause fatigue. Keep a single neural model across the population.",
        "Bernoulli clicks from competing recall and fatigue effects with variable recovery time.",
        "A looser frequency cap permits substantially longer exposure histories.",
        ("decay", "frequency"),
        metric="nll",
    ),
    _choice(
        "dispatch",
        "Which representation transfers across city districts?",
        "A pickup, destination and driver each have two map coordinates, followed by driver "
        "rating and queue delay. Dispatchers prefer nearby drivers, especially along the route. "
        "Rank the chosen driver using only this snapshot." + _SLATE,
        "Noisy dispatch decisions depend on distance, heading, delay and service quality.",
        "A new district changes the absolute coordinate range and the typical journey length.",
        ("relative", "geometry"),
    ),
    _choice(
        "lesson-fit",
        "How small can an adaptive practice recommender be?",
        "Each exercise lists three student skill estimates followed by three required skill "
        "levels, then a novelty score and a time burden. Predict which exercise a student "
        "attempts. A single weak skill can discourage a choice." + _SLATE,
        "Simulated course selections with asymmetric prerequisite costs and noisy preferences.",
        "The next cohort has less balanced skill profiles, with a wider spread of requirements.",
        ("gaps", "bottleneck"),
        compact=True,
    ),
]


def _images(slug, split, rng, n):
    test = split == "test"
    if slug in ("slanted-writing", "scanner-bands"):
        scans, labels = _digit_splits()[split]
        order = rng.permutation(len(scans))
        x = scans[order]
        n = len(x)
        if slug == "slanted-writing":
            lean = rng.uniform(*((-0.55, -0.18) if test else (-0.12, 0.38)), (n, 1, 1))
            col = np.arange(8) - lean * (np.arange(8)[:, None] - 3.5)
            low = np.floor(col).astype(int)
            weight = col - low
            padded = np.pad(x[:, 0], ((0, 0), (0, 0), (3, 3)))
            left = np.take_along_axis(padded, low + 3, axis=2)
            right = np.take_along_axis(padded, low + 4, axis=2)
            shifted = (
                left * (1 - weight) + right * weight + rng.normal(0, 0.055, col.shape)
            )
            return shifted[:, None].clip(0, 1), labels[order]
        rows = x + rng.normal(0, 0.21, (n, 1, 8, 1))
        cols = x + rng.normal(0, 0.38 if test else 0.17, (n, 1, 1, 8))
        channels = np.concatenate([rows, cols], axis=1)
        return (channels + rng.normal(0, 0.08, channels.shape)).clip(0, 1), x
    if slug == "optical-flow":
        texture = rng.normal(size=(n, 10, 10))
        label = rng.integers(4, size=n)
        second = np.empty((n, 8, 8))
        for j, (r, c) in enumerate(((1, 2), (1, 0), (2, 1), (0, 1))):
            second[label == j] = texture[label == j, r : r + 8, c : c + 8]
        pair = np.stack([texture[:, 1:9, 1:9], second], axis=1)
        gain = rng.uniform(0.45 if test else 0.75, 1.2, (n, 2, 1, 1))
        return gain * pair + rng.normal(0, 0.95 if test else 0.72, pair.shape), label

    # Independent random fields with subpixel source centers.
    y, x = np.mgrid[:8, :8]

    def field(width):
        a, b = rng.uniform(-0.5, 7.5, (2, n, 3, 1, 1))
        amp = rng.uniform(0.2, 0.9, (n, 3, 1, 1))
        d2 = (x - a) ** 2 + (y - b) ** 2
        return (amp * np.exp(-d2 / (2 * width**2))).max(axis=1, keepdims=True)

    if slug == "film-pits":
        target = field(0.93 if test else 0.72)
        sx, sy = rng.uniform(-1, 1, (2, n, 1, 1, 1))
        slope = (sx * (x - 3.5) + sy * (y - 3.5)) * (0.11 if test else 0.05)
        image = rng.uniform(0.5, 1.0, (n, 1, 1, 1)) + slope - target
        return image * rng.uniform(0.75, 1.25, (n, 1, 1, 1)) + rng.normal(
            0, 0.06, image.shape
        ), target
    if slug == "dye-unmixing":
        a = field(0.86)
        b = field(1.3 if test else 1.0) * (1.4 if test else 1.0)
        rgb = np.concatenate([a + 0.4 * b, 0.7 * a + 0.7 * b, 0.1 * a + b], axis=1)
        return (rgb + rng.normal(0, 0.055, rgb.shape)).clip(0, 1), a
    raise ValueError(slug)


def _requests(slug, split, rng, n):
    test = split == "test"
    shape = (n, 12)

    def common(value):
        return np.broadcast_to(value, shape)

    def rank(fields, utility):
        choice = (utility + rng.gumbel(size=shape)).argmax(axis=1)
        return np.stack(fields, axis=-1), choice

    if slug == "appointments":
        preferred = common(rng.normal(0.99 if test else 0.55, 0.15, (n, 1)) % 1)
        offered = rng.uniform(size=shape)
        flex = common(rng.uniform(size=(n, 1)))
        rating, fee = rng.uniform(size=(2, *shape))
        gap = np.abs(offered - preferred)
        cost = np.minimum(gap, 1 - gap) * (17 - 11 * flex)
        return rank(
            [preferred, offered, flex, rating, fee], 2 * rating - 1.6 * fee - cost
        )
    if slug == "seller-trust":
        counts = np.rint(np.exp(rng.uniform(0, 4.2 if test else 6.1, shape)))
        satisfaction = rng.beta(5, 2, shape)
        fraction = rng.binomial(counts.astype(int), satisfaction) / counts
        shipping, quality = rng.uniform(size=(2, *shape))
        risk = common(rng.uniform(size=(n, 1)))
        trust = (fraction * counts + 5) / (counts + 7) - 1.4 * risk / np.sqrt(
            counts + 7
        )
        return rank(
            [fraction, counts / 100, shipping, quality, risk],
            9 * trust + 1.7 * quality - 1.3 * shipping,
        )
    if slug == "ad-wearout":
        repeats = rng.integers(1, 41 if test else 19, size=n) / 10
        elapsed = rng.exponential(0.6, n)
        affinity, quality = rng.normal(size=(2, n))
        risk = rng.uniform(size=n)
        recall = 1.4 * np.tanh(3 * repeats)
        fatigue = (1.25 + 3 * risk) * repeats * np.exp(-1.5 * elapsed)
        logit = -1.0 + 1.2 * affinity + 0.9 * quality + recall - fatigue
        x = np.stack([repeats, elapsed, affinity, quality, risk], axis=-1)
        return x, rng.binomial(1, 1 / (1 + np.exp(-logit)))
    if slug == "dispatch":
        origin = rng.normal(2.8 if test else 0, 0.9, (n, 1, 2))
        route = rng.normal(0, 1.7 if test else 1.0, (n, 1, 2))
        delta = rng.normal(size=(*shape, 2))
        rating, delay = rng.uniform(size=(2, *shape))
        distance = np.linalg.norm(delta, axis=2)
        cosine = (delta * route).sum(axis=2) / (
            distance * np.linalg.norm(route, axis=2) + 1e-5
        )
        fields = [common(origin[..., j]) for j in range(2)]
        fields += [common((origin + route)[..., j]) for j in range(2)]
        fields += [(origin + delta)[..., j] for j in range(2)]
        return rank(
            fields + [rating, delay],
            1.6 * rating - delay - 2.5 * distance + 1.5 * cosine,
        )
    if slug == "lesson-fit":
        profile = rng.normal(size=(n, 1, 1)) + rng.normal(
            0, 1.2 if test else 0.6, (n, 1, 3)
        )
        difficulty = rng.normal(0, 1.35 if test else 1.0, (*shape, 3))
        novelty, burden = rng.uniform(size=(2, *shape))
        gaps = difficulty - profile
        penalty = 1.6 * np.maximum(gaps.max(axis=2), 0) + 0.5 * np.abs(gaps).mean(
            axis=2
        )
        fields = [common(profile[..., j]) for j in range(3)]
        fields += [difficulty[..., j] for j in range(3)]
        return rank(fields + [novelty, burden], 2 * novelty - 1.3 * burden - penalty)
    raise ValueError(slug)


def data(task, split, seed):
    rng = np.random.default_rng(seed)
    n = {"train": 3072, "val": 768, "test": 1024}[split]
    generate = _images if task.family == "vision" else _requests
    x, y = generate(task.slug, split, rng, n)
    dtype = torch.float32 if task.metric == "rmse" else torch.long
    return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=dtype)


# Participant model
class Camera(nn.Module):
    """Two stages of spatial processing followed by a global or dense readout."""

    def __init__(self, task, config):
        super().__init__()
        channels = {"scanner-bands": 2, "optical-flow": 2, "dye-unmixing": 3}.get(
            task.slug, 1
        )
        self.view = config["view"]
        w = int(config["width"])
        k = int(config["kernel"])
        self.stem = nn.Conv2d(
            channels * (2 if self.view == "detail" else 1), w, k, padding=k // 2
        )
        spacing = int(config.get("spacing", "1"))
        if config.get("mixing") == "separable":
            self.body = nn.Sequential(
                nn.Conv2d(w, w, 3, padding=spacing, dilation=spacing, groups=w),
                nn.Conv2d(w, w, 1),
            )
        else:
            self.body = nn.Conv2d(w, w, 3, padding=spacing, dilation=spacing)
        self.skip = None
        if task.metric == "nll":
            bins = int(config["bins"])
            pool = nn.AvgPool2d if config["reduction"] == "mean" else nn.MaxPool2d
            classes = 10 if task.slug == "slanted-writing" else 4
            self.head = nn.Sequential(
                pool(8 // bins), nn.Flatten(), nn.Linear(w * bins * bins, classes)
            )
        else:
            self.head = nn.Conv2d(w, 1, 1)
            if config["head"] == "pixel-skip":
                self.skip = nn.Conv2d(channels, 1, 1, bias=False)

    def forward(self, x):
        raw = x
        if self.view == "centered":
            x = x - x.mean(dim=(2, 3), keepdim=True)
        elif self.view in ("detail", "smooth"):
            avg = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
            x = torch.cat([x, x - avg], 1) if self.view == "detail" else avg
        prediction = self.head(F.silu(self.body(F.silu(self.stem(x)))))
        return prediction if self.skip is None else prediction + self.skip(raw)


class DecisionNetwork(nn.Module):
    """Per-impression or permutation-equivariant slate logits with optional feature crosses."""

    def __init__(self, task, config):
        super().__init__()
        self.features = config["features"]
        self.interaction = config["interaction"]
        self.binary = task.slug == "ad-wearout"
        raw = 8 if task.slug in ("dispatch", "lesson-fit") else 5
        expanded = {
            "phase": 7,
            "wrapped": 5,
            "log-count": 5,
            "shrinkage": 6,
            "decay": 6,
            "frequency": 6,
            "relative": 6,
            "geometry": 5,
            "gaps": 8,
            "bottleneck": 6,
        }
        features = expanded.get(self.features, raw)
        w = int(config["width"])
        self.encoder = nn.Linear(features, w)
        if self.interaction != "plain":
            self.modulator = nn.Linear(features, w)
        activation = nn.SiLU if config["activation"] == "silu" else nn.ReLU
        self.nonlin = activation()
        self.layer = (
            nn.Sequential(nn.Linear(w, w), activation())
            if config["depth"] == "2"
            else nn.Identity()
        )
        self.out = nn.Linear(w, 2 if self.binary else 1, bias=self.binary)

    def transform(self, x):
        kind = self.features
        if kind == "raw":
            return x
        if kind == "phase":
            phase = x[..., :2] * (2 * torch.pi)
            return torch.cat([phase.cos(), phase.sin(), x[..., 2:]], -1)
        if kind == "wrapped":
            delta = (x[..., 1:2] - x[..., :1] + 0.5).remainder(1) - 0.5
            return torch.cat([delta, delta.abs(), x[..., 2:]], -1)
        if kind in ("log-count", "shrinkage"):
            rating, volume = x[..., :1], x[..., 1:2] * 100
            if kind == "shrinkage":
                rating = torch.cat(
                    [(rating * volume + 6) / (volume + 8), (volume + 8).rsqrt()], -1
                )
            return torch.cat([rating, volume.log1p(), x[..., 2:]], -1)
        if kind == "decay":
            return torch.cat([x, x[..., :1] * (-x[..., 1:2]).exp()], -1)
        if kind == "frequency":
            return torch.cat([x, x[..., :1].log1p() / (0.25 + x[..., 1:2])], -1)
        if kind in ("relative", "geometry"):
            route = x[..., 2:4] - x[..., :2]
            offset = x[..., 4:6] - x[..., :2]
            if kind == "geometry":
                direction = F.cosine_similarity(route, offset, dim=-1).unsqueeze(-1)
                return torch.cat(
                    [
                        route.norm(dim=-1, keepdim=True),
                        offset.norm(dim=-1, keepdim=True),
                        direction,
                        x[..., 6:],
                    ],
                    -1,
                )
            return torch.cat([route, offset, x[..., 6:]], -1)
        gaps = x[..., 3:6] - x[..., :3]
        if kind == "gaps":
            return torch.cat([gaps, gaps.abs(), x[..., 6:]], -1)
        if kind == "bottleneck":
            return torch.cat([gaps, gaps.amax(dim=-1, keepdim=True), x[..., 6:]], -1)
        raise ValueError(kind)

    def forward(self, x):
        values = self.transform(x)
        code = self.encoder(values)
        if self.interaction == "cross":
            code = code * (1 + self.modulator(values))
        elif self.interaction == "gate":
            code = code * torch.sigmoid(self.modulator(values))
        scores = self.out(self.layer(self.nonlin(code)))
        return scores if self.binary else scores.squeeze(-1)


def build(task, config):
    return (
        Camera(task, config)
        if task.family == "vision"
        else DecisionNetwork(task, config)
    )
