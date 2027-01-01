"""Paired architectural interventions on existing, independently split ML inputs.

Each question changes two binary mechanisms. The four arms share the training
recipe and the initialization of every common layer. The input owner supplies
only data and provenance, never a model, configuration or reference score.
"""

import inspect
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import language, plateau_structured, recsys, structured, vision
from .spec import Task

# Set from validation-only pilots. Each evaluation pack uses the same
# paired initializations for all four arms, with no optional stopping.
REFIT_COUNT = 24

# Each development budget is fixed across arms. Shorter schedules retain
# differences in sample efficiency before convergence on small tasks.
_STEPS = {
    "token-mixture": 48,
    "indent-layout": 32,
    "call-boundary": 16,
    "closure-context": 24,
    "calendar-scale": 20,
    "media-routing": 48,
    "market-calibration": 48,
    "stroke-pooling": 24,
    "canvas-borders": 16,
    "ink-channels": 48,
    "gap-receptive-field": 56,
    "noise-threshold": 32,
    "cloud-origin": 48,
    "bag-proportions": 48,
    "panel-coverage": 24,
    "assay-modulation": 16,
    "progression-residual": 24,
}


class Prefix(nn.Module):
    """Pool a complete observed prefix before predicting a single target."""

    def __init__(self, vocab, outputs, active):
        super().__init__()
        self.active = active
        self.token = nn.Embedding(vocab, 24)
        self.head = nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, outputs))
        if "bigrams" in active:
            self.mix = nn.Linear(48, 24)
        if "salience" in active:
            self.score = nn.Linear(24, 1)
        if "position" in active:
            self.pos = nn.Parameter(torch.randn(24, 24) * 0.3)
        if "local_conv" in active:
            self.conv = nn.Conv1d(24, 24, 3, padding=1)
        if "symbol_gate" in active:
            self.gate = nn.Embedding(vocab, 1)

    def forward(self, x):
        a = self.active
        h = self.token(x)
        if "position" in a:
            age = torch.arange(x.size(1), device=x.device) - (x.size(1) - 1)
            h = h * (1 + self.pos) * torch.exp(0.22 * age[:, None])
        if "bigrams" in a:
            prev = F.pad(h[:, :-1], (0, 0, 1, 0))
            h = h + torch.tanh(self.mix(torch.cat((prev, h), -1)))
        if "local_conv" in a:
            h = F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        if "symbol_gate" in a:
            h = h * self.gate(x).sigmoid()
        weights = h.new_zeros(x.shape)
        if "salience" in a:
            weights = weights + self.score(h).squeeze(-1)
        if "ignore_pad" in a:
            weights = weights.masked_fill(x == 0, -1e4)
        if "recency" in a:
            weights = weights + torch.arange(x.size(1), device=x.device) * 0.5
        if "match_query" in a:
            # All but the final query are eligible keys.
            weights[:, :-1] += (h[:, :-1] * h[:, -1:]).sum(-1) / h.size(-1) ** 0.5
            weights[:, -1] = -1e4
        if "next_value" in a:
            h = F.pad(h[:, 1:], (0, 0, 0, 1))
        if "max_pool" in a:
            z = h.amax(1)
        else:
            z = (weights.softmax(1).unsqueeze(-1) * h).sum(1)
        if "last_skip" in a:
            z = z + h[:, -1]
        if "end_product" in a:
            z = z + z * h[:, -1]
        return self.head(z)


class History(nn.Module):
    """Predict group and conditional slot log probabilities for the full catalog."""

    def __init__(self, active):
        super().__init__()
        self.active = active
        self.group = nn.Embedding(8, 24)
        self.slot = nn.Embedding(8, 24)
        self.coarse = nn.Linear(24, 8)
        self.fine = nn.Linear(24, 64)
        if "event_gate" in active:
            self.gate = nn.Linear(24, 1)
        if "shared_slots" in active:
            self.shared = nn.Linear(24, 8)
        if "clock_embedding" in active:
            self.clock = nn.Linear(1, 24)

    def forward(self, x):
        a = self.active
        g, s, tag, request = x[..., :4].long().unbind(-1)
        age = x[..., 4]
        events = self.group(g) + self.slot(s)
        weights = torch.zeros_like(age)
        if "last_window" in a:
            weights[:, :-4] = -1e4
        if "event_gate" in a:
            weights += self.gate(events).squeeze(-1)
        if "weekday_match" in a:
            weights += 3 * (tag == request)
        if "save_gate" in a:
            weights += 2 * tag
        if "category_match" in a:
            weights += 3 * (g == request)
        if "age_decay" in a:
            weights -= age * 0.4
        if "clock_embedding" in a:
            events = events + self.clock(torch.log1p(age).unsqueeze(-1))
        h = (weights.softmax(1).unsqueeze(-1) * events).sum(1)
        if "last_skip" in a:
            h = h + events[:, -1]
        if "query_skip" in a:
            h = h + self.group(request[:, 0])
        if "unit_norm" in a:
            h = F.normalize(h, dim=-1)
        coarse = self.coarse(h).log_softmax(-1)
        fine = self.fine(h).view(-1, 8, 8)
        if "shared_slots" in a:
            fine = fine + self.shared(h)[:, None, :]
        return (coarse[:, :, None] + fine.log_softmax(-1)).flatten(1)


class Slate(nn.Module):
    """Share an item scorer across candidates within a request."""

    def __init__(self, inputs, bounded, active):
        super().__init__()
        self.active = active
        self.bounded = bounded
        self.embed = nn.Linear(inputs, 24)
        self.read = nn.Linear(24, 1)
        if active & {"products", "distance"}:
            # Draw both initializations in a fixed order so the gap branch in
            # the combined arm starts at exactly its single-arm weights.
            products = nn.Linear(inputs // 2, 24)
            distance = nn.Linear(inputs // 2, 24)
            if "products" in active:
                self.cross = products
            if "distance" in active:
                self.gap = distance
        if "price_hinge" in active:
            self.price = nn.Linear(1, 24)
        if "similarity" in active:
            self.modality = nn.Linear(4, 24)
        if "density" in active:
            self.count = nn.Linear(1, 24)

    def forward(self, x):
        a = self.active
        if "center" in a:
            x = x - x.mean(1, keepdim=True)
        if "scale" in a:
            x = x / x.std(1, keepdim=True, correction=0).clamp_min(1e-4)
        if "rms_norm" in a:
            x = x / (x.square().mean(1, keepdim=True) + 1e-5).sqrt()
        if "budget_ratio" in a:
            budget, price, quality = x.unbind(-1)
            x = torch.stack((budget, price / budget.clamp_min(0.1), quality), -1)
        if "route" in a:
            first = x[..., 12:] > 0.5
            x = torch.cat(
                (x[..., :4], x[..., 4:8] * first, x[..., 8:12] * ~first, x[..., 12:]),
                -1,
            )
        if self.bounded:
            x = torch.tanh(2 * x)
        z = self.embed(x)
        if "products" in a or "distance" in a:
            u, v = x.chunk(2, -1)
            if "products" in a:
                z = z + self.cross(u * v)
            if "distance" in a:
                z = z + self.gap((u - v).abs())
        if "price_hinge" in a:
            reference = 1 if "budget_ratio" in a else x[..., :1]
            z = z + self.price((x[..., 1:2] - reference).relu())
        if "similarity" in a:
            z = z + self.modality(x[..., :4] * (x[..., 4:8] + x[..., 8:12]))
        if "density" in a:
            topic = x[..., :3]
            near = (
                torch.exp(-torch.cdist(topic, topic).square()).sum(-1, keepdim=True) - 1
            )
            z = z + self.count(near)
        if "context_max" in a:
            z = z - z.amax(1, keepdim=True)
        if "linear" in a:
            return self.read(z).squeeze(-1)
        return self.read(F.silu(z)).squeeze(-1)


class DigitReader(nn.Module):
    """Small local feature extractor followed by a spatial classifier."""

    def __init__(self, channels, kernel, active):
        super().__init__()
        self.active = active
        self.first = nn.Conv2d(channels, 12, kernel, padding=kernel // 2)
        self.second = nn.Conv2d(12, 12, 3, padding=1)
        self.head = nn.Linear(12 * 4 * 4, 10)
        if "channel_gate" in active:
            self.gate = nn.Linear(12, 12)

    def forward(self, x):
        a = self.active
        if "channel_gate" in a:
            x = 0.3 * x / x.mean((2, 3), keepdim=True).clamp_min(0.03)
        if "gray" in a:
            x = x.mean(1, keepdim=True).expand_as(x)
        if "standardize" in a:
            x = F.layer_norm(x, x.shape[1:])
        if "reflect" in a:
            x = F.pad(x, (self.first.padding[0],) * 4, mode="reflect")
            h = F.conv2d(x, self.first.weight, self.first.bias)
        else:
            h = self.first(x)
        if "group_norm" in a:
            h = F.group_norm(h, 3)
        h = h.relu()
        if "channel_gate" in a:
            h = h * self.gate(6 * h.mean((2, 3))).sigmoid()[:, :, None, None]
        if "max_pool" in a:
            h = F.max_pool2d(h, 2)
        else:
            h = F.avg_pool2d(h, 2)
        z = self.second(h).relu()
        if "residual" in a:
            z = z + F.group_norm(h, 3)
        if "global_pool" in a:
            z = F.adaptive_avg_pool2d(z, 1)
        return self.head(F.adaptive_avg_pool2d(z, 4).flatten(1))


class Match(nn.Module):
    """Two towers, with optional normalization and symmetric comparison."""

    def __init__(self, active):
        super().__init__()
        self.active = active
        self.tower = nn.Linear(64, 24)
        self.head = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, x):
        z = self.tower(x.flatten(2))
        if "unit_norm" in self.active:
            z = F.normalize(z, dim=-1) * 4
        d = z[:, 0] - z[:, 1]
        return self.head(d.abs() if "symmetric" in self.active else d)


class Restore(nn.Module):
    """Estimate all pixels using two spatial convolutions."""

    def __init__(self, mode, active):
        super().__init__()
        self.mode, self.active = mode, active
        self.first = nn.Conv2d(1, 12, 3, padding=1)
        self.last = nn.Conv2d(12, 1, 3, padding=1)
        if "mask_branch" in active:
            self.mask = nn.Conv2d(1, 12, 3, padding=1, bias=False)

    def forward(self, x):
        a = self.active
        image = x[:, :1]
        if "mask_branch" in a:
            observed = x[:, 1:]
            count = F.avg_pool2d(observed, 3, 1, 1)
            local = F.avg_pool2d(image, 3, 1, 1) / count.clamp_min(0.1)
            image = image + (1 - observed) * local
        if self.mode == "thumbnail":
            mode = "bilinear" if "bilinear" in a else "nearest"
            image = F.interpolate(image, 8, mode=mode)
        if "dilated" in a:
            h = F.conv2d(
                image, self.first.weight, self.first.bias, padding=2, dilation=2
            )
        else:
            h = self.first(image)
        if "mask_branch" in a:
            h = h + self.mask(1 - observed)
        if "soft_threshold" in a:
            h = F.softshrink(h, lambd=0.42)
        else:
            h = h.relu()
        if "dilated" in a:
            pred = F.conv2d(h, self.last.weight, self.last.bias, padding=2, dilation=2)
        else:
            pred = self.last(h)
        if "residual" in a:
            pred = pred + image
        if self.mode == "sensor-gap":
            pred = torch.where(x[:, 1:].bool(), image, pred)
        return pred.flatten(1)


class Bag(nn.Module):
    """Map elements independently and aggregate with a symmetric reduction."""

    def __init__(self, inputs, outputs, active):
        super().__init__()
        self.active = active
        self.embed = nn.Linear(inputs, 32)
        self.head = nn.Linear(32, outputs)
        if "gate" in active:
            self.gate = nn.Linear(32, 32)
        if "radius" in active:
            self.radius = nn.Linear(8, 32)

    def forward(self, x):
        a = self.active
        if "contrast" in a:
            x = F.layer_norm(x, (x.size(-1),))
        if "unit_scan" in a:
            x = F.normalize(x, dim=-1)
        if "center" in a:
            x = x - x.mean(1, keepdim=True)
        anchor = 0
        if "median_skip" in a:
            anchor = x.median(1).values
            x = x - anchor[:, None, :]
        if "clip" in a:
            x = 2 * torch.tanh(x / 2)
        h = self.embed(x)
        if "radius" in a:
            centers = 0.4 * torch.arange(8, device=x.device)
            delta = x.norm(dim=-1, keepdim=True) - centers
            h = h + self.radius(torch.exp(-12 * delta.square()))
        h = F.silu(h)
        if "gate" in a:
            h = h * self.gate(h).sigmoid()
        pooled = h.amax(1) if "max_pool" in a else h.mean(1)
        return self.head(pooled).squeeze(-1) + anchor


class Table(nn.Module):
    """One hidden layer shared across the entire measurement vector."""

    def __init__(self, inputs, outputs, active):
        super().__init__()
        self.active = active
        self.input = nn.Linear(inputs, 24)
        self.head = nn.Linear(24, outputs)
        if "assay_gate" in active:
            self.gate = nn.Linear(inputs, 24)
        if "linear_skip" in active:
            self.shortcut = nn.Linear(inputs, outputs)
            nn.init.zeros_(self.shortcut.weight)
            nn.init.zeros_(self.shortcut.bias)
        if "sentinel" in active:
            self.sentinel = nn.Parameter(torch.full((inputs,), -2.0))
        if "squares" in active:
            self.quad = nn.Linear(inputs, 24, bias=False)

    def forward(self, x):
        a = self.active
        if x.ndim == 3:
            x, present = x.unbind(-1)
            if "sentinel" in a:
                x = x + self.sentinel * (1 - present)
            if "block_scale" in a:
                coverage = present.view(-1, 3, 10).mean(-1).clamp_min(0.25)
                x = x / coverage.repeat_interleave(10, dim=-1)
        if "signed_log" in a:
            x = x.sign() * x.abs().log1p()
        z = self.input(x)
        if "squares" in a:
            z = z + self.quad(x.square())
        if "layer_norm" in a:
            z = F.layer_norm(z, (24,))
        if "assay_gate" in a:
            z = z * self.gate(x).sigmoid()
        z = (0.25 * z).tanh() if "tanh" in a else z.relu()
        out = self.head(z)
        if "linear_skip" in a:
            out = out + self.shortcut(x)
        return out.squeeze(-1)


class Forecast(nn.Module):
    """Four-horizon MLP with optional window transforms and a residual path."""

    def __init__(self, length, active):
        super().__init__()
        self.active = active
        self.net = nn.Sequential(nn.Linear(length, 32), nn.SiLU(), nn.Linear(32, 4))

    def forward(self, x):
        a = self.active
        skip = 0
        if "seasonal_skip" in a:
            skip = x[:, -8:-4]
        if "phase_mean" in a:
            cycle = x.view(-1, 3, 8).mean(1)
            x = cycle.repeat(1, 3)
        if "last_skip" in a:
            skip = x[:, -1:]
        if "increments" in a:
            x = F.pad(x.diff(dim=1), (1, 0))
        return self.net(x) + skip


class Trace(nn.Module):
    """Shared temporal filters for single- or dual-channel classifications."""

    def __init__(self, channels, active):
        super().__init__()
        self.active = active
        self.conv = nn.Conv1d(channels, 24, 5, padding=2)
        self.read = nn.Linear(24, 2)
        if "lag_products" in active:
            self.cross = nn.Linear(8, 24)

    def forward(self, x):
        a = self.active
        x = x.unsqueeze(1) if x.ndim == 2 else x.transpose(1, 2)
        if "standardize" in a:
            x = F.layer_norm(x, (x.size(-1),))
        if "dilated" in a:
            h = F.conv1d(x, self.conv.weight, self.conv.bias, padding=4, dilation=2)
        else:
            h = self.conv(x)
        h = F.gelu(h)
        z = h.amax(-1) if "max_pool" in a else h.mean(-1)
        if "lag_products" in a:
            features = [
                (x[:, :, k:] * x.flip(1)[:, :, :-k]).mean(-1) for k in range(1, 5)
            ]
            z = z + self.cross(torch.cat(features, -1))
        return self.read(z)


@dataclass(frozen=True)
class Question:
    dataset: str
    slug: str
    model: type[nn.Module]
    args: tuple[int | str, ...]
    axes: tuple[str, str]
    title: str
    design: str
    hypothesis: str
    problem: str = ""


_QUESTIONS = (
    Question(
        "byte",
        "byte-bigrams",
        Prefix,
        (129, 129),
        ("bigrams", "last_skip"),
        "Do bigrams add value when the last byte has a direct path?",
        "Start with mean-pooled byte embeddings. Add a learned projection of adjacent embeddings and a direct last-byte path to the pooled vector.",
        "The final byte is often ambiguous after whitespace. A larger bigram gain with the skip would support combining local transitions with an explicit boundary signal.",
        "Predict the next Python source byte from the last 24 bytes, including comments and whitespace. Values above 127 share class 128.",
    ),
    Question(
        "token-kind",
        "token-mixture",
        Prefix,
        (6, 6),
        ("last_skip", "recency"),
        "Does a last-token skip complement a recency bias?",
        "Add the last token embedding directly to the pooled vector. Independently bias pooling logits by 0.5 per position toward the end of the prefix.",
        "Both paths emphasize recent syntax. A direct skip preserves the last token exactly, whereas recency also carries evidence from its neighbors.",
    ),
    Question(
        "indent",
        "indent-layout",
        Prefix,
        (256, 3),
        ("position", "max_pool"),
        "Do absolute positions help max pooling anticipate indentation?",
        "Multiply embeddings by learned position gains with exponential decay at rate 0.22 per step back from the end. Independently switch the readout from the mean to the maximum of each channel.",
        "Max pooling preserves strong whitespace or punctuation responses but discards location. A larger position gain under max pooling would indicate that placement helps interpret these peaks.",
    ),
    Question(
        "call",
        "call-boundary",
        Prefix,
        (256, 2),
        ("ignore_pad", "local_conv"),
        "Does masking padded positions change the value of a local convolution?",
        "Exclude zero padding from the pooled mean and apply a three-byte convolution with GELU before pooling. The convolution still sees the line boundary.",
        "Padding length can reveal where a name occurs on its line. Masking the readout may protect short names from dilution while retaining local boundary cues in the convolution.",
    ),
    Question(
        "suffix",
        "suffix-gates",
        Prefix,
        (256, 26),
        ("symbol_gate", "end_product"),
        "Can per-character gates improve an endpoint-conditioned spelling model?",
        "Test a learned sigmoid gate for each symbol and an elementwise product of the prefix mean with the final embedding added to the mean.",
        "Multiplying the pooled prefix by the last character couples stem and suffix evidence. A gate could hide padding and common stem characters or weaken the endpoint twice.",
    ),
    Question(
        "delimiter",
        "closure-context",
        Prefix,
        (256, 3),
        ("bigrams", "max_pool"),
        "Can maximum pooling preserve local cues for closing brackets?",
        "Add a residual projection of consecutive bytes. Independently switch the readout from a mean to a channelwise maximum.",
        "A rare opener or call prefix can be diluted by the rest of the line. A maximum could preserve strong pair features or favor a distracting earlier expression.",
    ),
    Question(
        "marked",
        "marker-values",
        Prefix,
        (9, 8),
        ("salience", "next_value"),
        "Can token salience and a one-step value shift work together?",
        "Learn a scalar pooling score for each token. Separately shift the value stream one position toward the start, filling the last value with zeros.",
        "Weighted pooling can identify a marker without representing what follows it. A large joint gain with weak single effects would support separating selection from value transport.",
    ),
    Question(
        "binding",
        "key-alignment",
        Prefix,
        (16, 8),
        ("match_query", "next_value"),
        "Does query matching require a shifted value stream?",
        "Score earlier keys by scaled dot product with the final token. Independently shift values left one position so each key can supply its successor.",
        "An earlier occurrence of the query identifies a position. Shifting values tests whether that match becomes useful only when the selected position can deliver its neighbor.",
    ),
    Question(
        "session-turn",
        "session-tail",
        History,
        (),
        ("last_window", "event_gate"),
        "Does a learned event gate still help inside a short listening window?",
        "Test limiting the history average to the last four plays and replacing equal weights with softmax scores learned from event embeddings.",
        "Windowing excludes older preferences. The gate may then isolate exploratory plays or overfit a few highly weighted tracks.",
    ),
    Question(
        "lessons",
        "lesson-transfer",
        History,
        (),
        ("last_skip", "shared_slots"),
        "Does a last-event skip help transfer lesson transitions across subjects?",
        "Add the last event to the history mean. Test an additional slot predictor whose logits are shared across all eight subject-specific heads.",
        "Review visits blur order in the mean history. A direct path from the last event may expose a transition that a shared slot branch can learn across many courses.",
    ),
    Question(
        "weekly",
        "calendar-scale",
        History,
        (),
        ("weekday_match", "unit_norm"),
        "Should calendar-weighted grocery histories have fixed norm?",
        "Increase the pooling logit of each weekday match by three. Independently rescale the pooled history to unit Euclidean norm.",
        "The number of comparable weekdays varies by household. Normalization may stabilize the decoder across different match counts or remove an informative confidence signal.",
    ),
    Question(
        "intent-strength",
        "save-transfer",
        History,
        (),
        ("save_gate", "shared_slots"),
        "Can shared slot features benefit from a save-weighted history?",
        "Increase the pooling logit of a save by two. Add a common vector of slot logits to every group-specific slot prediction.",
        "Casual views dilute preference evidence for both tokens. A shared slot branch may learn common patterns faster after gating, or become redundant once saves dominate.",
    ),
    Question(
        "query-history",
        "query-paths",
        History,
        (),
        ("category_match", "query_skip"),
        "Should a product query enter both history selection and the decoder?",
        "Increase the pooling logit of same-category purchases by three. Test a separate path that adds the query embedding to the pooled history.",
        "Selecting matching purchases should sharpen brand evidence. Injecting the category embedding also helps group prediction but may overpower the selected brand features.",
    ),
    Question(
        "uneven-time",
        "age-encoding",
        History,
        (),
        ("age_decay", "clock_embedding"),
        "Does a learned clock add value after time decay?",
        "Reduce each event's pooling logit by 0.4 per day of age. Also test adding a learned linear projection of log(1 + age) to each event.",
        "Decay changes which store visits contribute. An age embedding may retain information about absolute staleness that normalized weights discard.",
    ),
    Question(
        "support-search",
        "playbook-scale",
        Slate,
        (5, False),
        ("rms_norm", "linear"),
        "Does per-query channel normalization make a linear playbook ranker competitive?",
        "Normalize each input channel by its root mean square across the fourteen candidates. Separately remove the SiLU activation from the shared scorer.",
        "Channel scales differ across queries and splits. Normalizing each channel may let a linear scorer combine lexical and semantic evidence more reliably.",
    ),
    Question(
        "bundle",
        "accessory-metrics",
        Slate,
        (12, False),
        ("products", "distance"),
        "Do coordinate products complement absolute compatibility gaps?",
        "Add learned projections of pairwise coordinate products and absolute coordinate differences to the same hidden layer of a shared scorer.",
        "Products reward agreement in direction and scale. Absolute gaps can distinguish close matches from large but misaligned coordinates. A negative interaction would suggest overlapping signals.",
    ),
    Question(
        "price-band",
        "budget-threshold",
        Slate,
        (3, False),
        ("budget_ratio", "price_hinge"),
        "Should a hotel ranker measure excess cost in budget-relative units?",
        "Represent price in budget units and test an extra projection for positive excess over budget. The excess uses the same units as the price input.",
        "A hinge isolates offers above budget. Expressing both price and the hinge in relative units may stabilize comparisons across budgets or obscure absolute costs.",
    ),
    Question(
        "creative",
        "media-routing",
        Slate,
        (13, False),
        ("route", "similarity"),
        "Should a reliability gate precede viewer–media feature products?",
        "Zero the unreliable embedding and add a shared projection of the summed viewer–modality coordinate products. Routing applies before computing products.",
        "A route can suppress the noisy modality but leaves the network to infer viewer agreement. Products may help most when computed only on trusted embeddings.",
    ),
    Question(
        "slate-scale",
        "market-calibration",
        Slate,
        (2, True),
        ("center", "scale"),
        "Does centering recommendation scores change the benefit of rescaling them?",
        "Center each channel on its slate mean and independently divide it by its within-slate population standard deviation. All arms then bound each channel with tanh(2x) before the same nonlinear head.",
        "Scale changes the relative weight of the two channels. Centering can prevent large request offsets from moving hidden units into saturation after division by a small spread.",
    ),
    Question(
        "novelty",
        "story-density",
        Slate,
        (4, False),
        ("density", "context_max"),
        "Does story density help more when each hidden feature is compared with its slate maximum?",
        "Add a soft count of neighboring topics using a Gaussian kernel. Test subtracting the slate maximum of each hidden feature before applying SiLU.",
        "A local neighbor count describes repeated coverage. Relative hidden activations could calibrate that count against the rest of the slate or suppress it when many items repeat.",
    ),
    Question(
        "digit-pooling",
        "stroke-pooling",
        DigitReader,
        (1, 3),
        ("max_pool", "residual"),
        "Do peak stroke features benefit from a shortcut around the second convolution?",
        "Compare 2×2 average and maximum pooling after the first layer. Independently add the three-group normalized pooled maps to the second layer's output.",
        "Max pooling keeps narrow stroke responses. Their direct contribution at the classifier could recover fine details or duplicate high responses already retained by the second layer.",
        "Classify a centered 8×8 grayscale scan as one of ten digits using both convolutional stages.",
    ),
    Question(
        "scan-pairs",
        "digit-matching",
        Match,
        (),
        ("unit_norm", "symmetric"),
        "Does tower normalization change the value of a symmetric pair comparison?",
        "Rescale each scan embedding to norm four and replace the signed difference between embeddings with its absolute value before classification.",
        "Absolute differences remove arbitrary scan ordering. Unit norms may make those distances more comparable or remove useful information about stroke strength.",
        "Given two distinct handwritten scans, decide whether they show the same digit. Use a shared encoder and only binary pair labels.",
    ),
    Question(
        "thumbnail",
        "thumbnail-detail",
        Restore,
        ("thumbnail",),
        ("bilinear", "residual"),
        "Does bilinear upsampling reduce the work of a residual image decoder?",
        "Switch from nearest-neighbor to bilinear interpolation and add an optional path from the upsampled thumbnail directly to the predicted image.",
        "The shortcut passes interpolation errors directly to the output. Smoothing block edges may simplify residual prediction at the cost of softening narrow strokes.",
        "Restore all 64 intensities of an 8×8 digit from the 4×4 grid of nonoverlapping block averages.",
    ),
    Question(
        "canvas",
        "canvas-borders",
        DigitReader,
        (1, 3),
        ("reflect", "global_pool"),
        "Can global pooling mitigate the effect of reflected canvas borders?",
        "Use reflection instead of zero padding at the first convolution. Separately reduce the final feature maps to global channel means before the fixed-size readout.",
        "Reflection changes edge responses while global pooling removes precise location. A smaller border effect after pooling would suggest boundary details matter chiefly to location-specific weights.",
        "Predict one of ten digits placed at a variable offset on a 12×12 canvas. Use the entire canvas without test-time alignment or cropping.",
    ),
    Question(
        "exposure",
        "exposure-norms",
        DigitReader,
        (1, 3),
        ("standardize", "group_norm"),
        "Should a digit CNN normalize both the scan and its first feature maps?",
        "Standardize intensities within each scan and test three-group normalization of first-layer feature maps before rectification.",
        "Input standardization removes global brightness shifts before filtering. Group normalization may recover similar invariance after filtering or stabilize a different source of activation variation.",
        "Classify 8×8 grayscale digit scans under unknown gain, brightness offset and read noise. Each prediction must use only the supplied scan.",
    ),
    Question(
        "ink-tint",
        "ink-channels",
        DigitReader,
        (3, 7),
        ("gray", "channel_gate"),
        "Does channel recalibration depend on color information?",
        "Replicate the channel mean across the three input planes. The separate recalibration path balances input channels before grayscale conversion and gates 7×7 convolution features using global averages.",
        "A learned channel gate can specialize in tint as well as stroke patterns. Compare its gain with and without chromatic variation to identify reliance on the changing palette.",
        "Classify RGB handwriting scans as one of ten digits. Ink tint correlates with digit class during training, and the palette can change at deployment.",
    ),
    Question(
        "sensor-gap",
        "gap-receptive-field",
        Restore,
        ("sensor-gap",),
        ("mask_branch", "dilated"),
        "Does explicit mask encoding help a dilated inpainting network?",
        "Fill gaps with observed 3×3 neighborhood means and add a convolution over the missingness mask. Test dilation two on both image convolutions.",
        "Dilation sees beyond a missing strip but skips adjacent observations. Mask features may help distinguish unavailable neighbors from valid background in a larger receptive field.",
        "Restore a missing strip of an 8×8 digit from zero-filled pixels and a validity mask. Copy observed pixels exactly. Score all 64 intensities.",
    ),
    Question(
        "grain",
        "noise-threshold",
        Restore,
        ("grain",),
        ("soft_threshold", "residual"),
        "Is soft thresholding more useful when predicting an image correction?",
        "Replace the hidden ReLU with signed soft shrinkage at threshold 0.42. Test adding the observed image directly to the predicted output.",
        "Soft shrinkage suppresses weak signed features. The residual path can preserve faint strokes that shrinkage might remove when reconstructing every intensity directly.",
        "Denoise a grayscale digit scan and predict all 64 clean intensities. Evaluate the unbounded predictions without output clipping.",
    ),
    Question(
        "batch-defect",
        "batch-aggregation",
        Bag,
        (4, 2),
        ("gate", "max_pool"),
        "Can element gates protect extreme pooling against noisy measurements?",
        "Apply a learned sigmoid gate to each part's hidden vector and compare channelwise maximum with mean pooling over the batch.",
        "Max pooling can preserve a single defective part but also amplifies benign extremes. A learned gate may suppress isolated deviations more effectively before max than before mean pooling.",
        "Classify unordered batches of twelve parts from four readings each. Only the pass or fail label for the whole batch is available.",
    ),
    Question(
        "geometry",
        "cloud-origin",
        Bag,
        (2, 2),
        ("center", "radius"),
        "Does centering help a radial feature separate elongated from round clouds?",
        "Subtract the cloud centroid and add a learned projection of eight Gaussian basis functions of point radius. Radius is measured in whichever coordinate frame the encoder receives.",
        "Radius from the camera origin confounds position and shape. Centering may make radial spread informative across unfamiliar viewing angles.",
        "Distinguish round from elongated objects using 24 unordered planar detections. The object center and camera orientation are unavailable.",
    ),
    Question(
        "contaminated",
        "robust-location",
        Bag,
        (2, 2),
        ("median_skip", "clip"),
        "Should a bounded sensor encoder estimate offsets from the coordinate median?",
        "Predict offsets from the coordinatewise median and test a smooth bound of two on encoder inputs. Apply the bound after subtracting any reference location.",
        "Bounding absolute readings can suppress legitimate position variation. A median baseline moves that bound onto residuals, where large values are more likely to mark a malfunction.",
        "Predict a two-dimensional location from seventeen unordered sensor readings. Faulty sensors are present and their identities are unknown.",
    ),
    Question(
        "digit-share",
        "bag-proportions",
        Bag,
        (64, 1),
        ("contrast", "unit_scan"),
        "Should scan contrast and intensity norm both be standardized?",
        "Standardize each flattened scan to zero mean and unit variance. Independently scale each resulting vector to unit Euclidean norm. All arms average learned scan features before the linear readout.",
        "Contrast normalization removes background offsets. Unit norm alone preserves these offsets and changes the scale reaching the encoder. The combination may suppress useful variation for estimating a proportion.",
    ),
    Question(
        "demand-cycle",
        "phase-forecast",
        Forecast,
        (24,),
        ("phase_mean", "seasonal_skip"),
        "Should a phase-averaged demand forecast be anchored to the last cycle?",
        "Replace the raw window with three copies of the phase-wise cycle mean. Separately add the corresponding four readings of the latest cycle to the output.",
        "Phase averaging smooths noise but erases differences between cycles. An explicit last-cycle baseline can reintroduce the recent level or carry forward noise the encoder removed.",
        "Forecast the next four demand readings from three consecutive eight-sample cycles. Future readings are unavailable.",
    ),
    Question(
        "pulse-direction",
        "pulse-spacing",
        Trace,
        (1,),
        ("dilated", "max_pool"),
        "Does wider filter spacing improve peak-based pulse classification?",
        "Test dilation two in a five-tap temporal convolution and replace mean pooling with maximum pooling over time.",
        "Dilation can span both pulse lobes while missing narrow peaks. Max pooling tests whether the wider filter produces a more discriminative single response.",
        "Determine the direction of a bipolar pulse in 32 noisy samples. The pulse location is unavailable.",
    ),
    Question(
        "trend",
        "increment-forecast",
        Forecast,
        (16,),
        ("increments", "last_skip"),
        "Can a level shortcut recover the information discarded by differencing?",
        "Replace levels with successive differences preceded by zero. Separately add the last observed reading to every output horizon.",
        "Increments isolate local changes and discard absolute level. A last-reading path restores that level but can also propagate the final observation's noise.",
        "Forecast four readings from sixteen observed values of a sensor with unknown gain, offset and weak oscillations. All transforms must use the observed window.",
    ),
    Question(
        "lead-lag",
        "lag-calibration",
        Trace,
        (2,),
        ("standardize", "lag_products"),
        "How does per-channel normalization affect lagged multiplicative features?",
        "Standardize each channel over time and add cross-channel product averages at delays of one to four samples in both directions.",
        "Lag products can reveal direction but respond to sensor scale and offset. Channel normalization may improve comparisons across delays or discard useful amplitude information.",
        "From 24 paired samples identify which of two noisy instruments leads the other. Neither the delay nor the clean signal is observed.",
    ),
    Question(
        "cultivar",
        "assay-modulation",
        Table,
        (13, 3),
        ("layer_norm", "assay_gate"),
        "Does normalization help assay-dependent gating in a small cultivar classifier?",
        "Apply layer normalization to the hidden preactivations and modulate each with a sigmoid gate computed directly from the thirteen measurements.",
        "Normalization reduces variation in hidden magnitudes. Input-conditioned gates may restore information about assay strength or overfit uncommon combinations in a small sample.",
        "Assign one of three cultivar labels to each wine sample using all thirteen standardized chemical measurements.",
    ),
    Question(
        "progression",
        "progression-residual",
        Table,
        (10, 1),
        ("tanh", "linear_skip"),
        "Does a direct linear path complement a saturating progression model?",
        "Replace ReLU with tanh(0.25x) and add a zero-initialized linear predictor from the original measurements to the network output.",
        "A bounded hidden layer can learn corrections around ordinary measurements. A shortcut may restore linear extrapolation lost in saturated units or amplify outliers.",
        "Predict standardized one-year progression from ten baseline measurements. No additional patient measurements are available.",
    ),
    Question(
        "panel-outage",
        "panel-coverage",
        Table,
        (30, 2),
        ("block_scale", "sentinel"),
        "Should coverage scaling also apply to learned missing values?",
        "Replace missing zeros with a learned value per measurement initialized two standard deviations below the mean. Independently divide each block after imputation by its observed fraction, floored at one quarter.",
        "Coverage scaling can restore the magnitude of observed inputs. During a complete outage it multiplies all ten imputed values by four, which could distort the decision.",
        "Classify a specimen from thirty standardized measurements arranged in three blocks of ten. A second channel marks the available readings.",
    ),
    Question(
        "assay-alcohol",
        "assay-curvature",
        Table,
        (12, 1),
        ("signed_log", "squares"),
        "Can signed logarithms stabilize quadratic assay features?",
        "Compress each reading with a signed log(1 + magnitude) and test adding a projection of the resulting squared measurements to the hidden layer.",
        "Squaring emphasizes extreme readings that a clipped instrument may suppress. Compressing before squaring may reduce sensitivity to extremes but weaken useful curvature.",
    ),
)


_DATASETS = {
    item.slug: (item, module)
    for module in (language, recsys, vision, structured, plateau_structured)
    for item in module.TASKS
}
_BY_SLUG = {q.slug: q for q in _QUESTIONS}


_FIXED_PARTITIONS = {"cultivar", "progression"}


def _task(q):
    original, _ = _DATASETS[q.dataset]
    shift = original.shift
    if q.dataset in _FIXED_PARTITIONS:
        shift += " Each pack samples 90% of these held-out rows, rounded down, without replacement. Packs can overlap."
    return Task(
        slug=q.slug,
        suite="interactions",
        family=original.family,
        title=q.title,
        problem=f"{q.problem or original.problem} {q.design}",
        source=f"{original.source} Input protocol shared with `{original.id}`.",
        shift=shift,
        metric="nll" if original.metric == "accuracy" else original.metric,
        choices={axis: ("off", "on") for axis in q.axes},
        steps=_STEPS.get(q.slug, 64),
        lr=0.006,
    )


TASKS = [_task(q) for q in _QUESTIONS]


def data(task, split, seed):
    original, module = _DATASETS[_BY_SLUG[task.slug].dataset]
    x, y = module.data(original, split, seed)
    if split == "test" and original.slug in _FIXED_PARTITIONS:
        order = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
        subset = order[: len(y) * 9 // 10]
        return x[subset], y[subset]
    return x, y


def build(task, config):
    q = _BY_SLUG[task.slug]
    return q.model(*q.args, {key for key, value in config.items() if value == "on"})


def starter(task):
    q = _BY_SLUG[task.slug]
    return (
        "import torch\nfrom torch import nn\nfrom torch.nn import functional as F\n\n"
        + inspect.getsource(q.model)
        + f"\n\ndef build(task):\n    config = {task.baseline!r}\n"
        + "    active = {k for k, v in config.items() if v == 'on'}\n"
        + f"    return {q.model.__name__}(*{q.args!r}, active)\n"
    )


def rationale(task):
    return _BY_SLUG[task.slug].hypothesis
