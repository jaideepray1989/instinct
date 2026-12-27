"""Open architecture problems. Each public starter is a complete standalone model.

The separate operator examples are learned inductive biases, not label generators.
Synthetic tasks randomize nuisance variables and sample fresh examples per split.
"""

from functools import cache
from inspect import getsource
from textwrap import indent

import numpy as np
import torch
from torch import nn

from .language import _corpus
from .spec import Task
from .vision import _digit_splits


class ByteReader(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.emb = nn.Embedding(129, 24)
        self.head = nn.Sequential(nn.Linear(24, 48), nn.GELU(), nn.Linear(48, outputs))

    def forward(self, x):
        return self.head(self.emb(x).mean(1))


class SessionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(20, 48), nn.GELU(), nn.Linear(48, 32))
        self.first = nn.Linear(32, 8)
        self.second = nn.Linear(32, 64)

    def forward(self, x):
        h = self.encoder(x).mean(1)
        group = self.first(h).log_softmax(1)
        slot = self.second(h).reshape(-1, 8, 8).log_softmax(2)
        return (group.unsqueeze(2) + slot).flatten(1)


class PointRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.score(x).squeeze(-1)


class SetReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(4, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.project(x).mean(1))


class DenseReader(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.body = nn.Sequential(
            nn.Flatten(), nn.Linear(inputs, 48), nn.GELU(), nn.Linear(48, outputs)
        )

    def forward(self, x):
        return self.body(x)


TASKS = []
_STARTERS = {}
_EXAMPLES = {}

_IMPORTS = """import torch
from torch import nn
"""


# Model source is exported as data. Only the starter class runs in the ordinary
# configuration path. Executing Python submissions requires the reviewed path.
def _model(layers, forward):
    return (
        _IMPORTS
        + f"""

class Model(nn.Module):
    def __init__(self):
        super().__init__()
{indent(layers.strip(), "        ")}

    def forward(self, x):
{indent(forward.strip(), "        ")}


def build(task):
    return Model()
"""
    )


def _register(family, source, shift, description, metric, initial, steps=80):
    def add(slug, title, problem, reason, example, *dims):
        task = Task(
            slug,
            "discovery",
            family,
            title,
            f"{description} {problem}",
            source,
            shift,
            metric,
            {},
            steps=steps,
        )
        TASKS.append(task)
        _STARTERS[task.id] = (initial, dims)
        _EXAMPLES[task.id] = (reason, example)

    return add


def build(task, config):
    if config:
        raise ValueError("Discovery uses an editable model, with no configuration axes")
    cls, dims = _STARTERS[task.id]
    return cls(*dims)


def starter(task):
    cls, dims = _STARTERS[task.id]
    args = ", ".join(map(str, dims))
    return (
        _IMPORTS
        + "\n\n"
        + getsource(cls)
        + f"\n\ndef build(task):\n    return {cls.__name__}({args})\n"
    )


def rationale(task):
    return _EXAMPLES[task.id][0]


def reference(task):
    return _EXAMPLES[task.id][1]


# Byte completion, conditional on a pair of plausible continuations. Context
# windows are the upstream byte benchmark's original, file-disjoint windows.
_byte = _register(
    "slm",
    "Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and "
    "language._corpus('byte') with binary next-byte and restoration targets.",
    "Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.",
    "Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order.",
    "nll",
    ByteReader,
)
_PAIRS = {
    "member-access": b"._",
    "line-wrap": b" \n",
    "list-boundary": b",:",
    "literal-style": b"'\"",
    "letter-case": b"sS",
    "call-or-index": b"([",
    "operator-end": b"=)",
}


@cache
def _byte_rows(slug, split):
    # For restoration tasks, move the missing byte to the target column.
    rows = _corpus("byte", split)
    offset = {"letter-case": 12, "literal-style": 0, "list-boundary": 18}.get(slug, 24)
    target = rows[:, offset]
    left, right = _PAIRS[slug]
    subset = rows[(target == left) | (target == right)]
    examples = np.concatenate(
        [subset[:, :offset], subset[:, offset + 1 :], subset[:, offset : offset + 1]],
        axis=1,
    )
    keys = np.ascontiguousarray(examples[:, :-1]).view("V24").ravel()
    unique, first = np.unique(keys, return_index=True)
    if split != "train":
        earlier = ["train"] if split == "val" else ["train", "val"]
        prior = np.concatenate([_byte_rows(slug, s)[0] for s in earlier])
        first = first[~np.isin(unique, prior)]
    return unique, examples[first]


def _bytes(task, split, rng, n):
    _, rows = _byte_rows(task.slug, split)
    pools = [np.flatnonzero(rows[:, -1] == c) for c in _PAIRS[task.slug]]
    k = min(n // 2, *map(len, pools))
    indices = np.concatenate([rng.choice(p, k, replace=False) for p in pools])
    rng.shuffle(indices)
    return rows[indices, :-1].astype("int64"), rows[indices, -1] == _PAIRS[task.slug][1]


def _reader(layers, code):
    return _model(
        "self.emb = nn.Embedding(129, 16)\n" + layers, "h = self.emb(x)\n" + code
    )


_byte(
    "member-access",
    "Member separator or name continuation?",
    "Predict the next byte. Distinguish a dot from an underscore in expressions and identifiers.",
    "Separate the suffix from the entire context so identifier endings survive averaging.",
    _reader(
        "self.head = nn.Sequential(nn.Linear(80, 48), nn.GELU(), nn.Linear(48, 2))",
        "return self.head(torch.cat([h.mean(1), h[:, -4:].flatten(1)], 1))",
    ),
    2,
)
_byte(
    "line-wrap",
    "Continue the line or break it?",
    "Predict the next byte. Distinguish a space from a newline across prose and Python code.",
    "A recurrent state can accumulate indentation runs while remembering the last operator.",
    _reader(
        """self.cell = nn.GRU(16, 32, batch_first=True)
self.head = nn.Linear(32, 2)""",
        "return self.head(self.cell(h)[1][0])",
    ),
    2,
)
_byte(
    "list-boundary",
    "Separator or block opener?",
    "Restore a missing separator between the first 18 and last 6 bytes. Distinguish a comma from a colon, including slice notation and documentation.",
    "Combine short patterns around the gap with the strongest preceding clause cue.",
    _reader(
        """self.conv = nn.Sequential(nn.Conv1d(16, 32, 4), nn.GELU())
self.head = nn.Linear(64, 2)""",
        """z = self.conv(h.transpose(1, 2))
return self.head(torch.cat([z[:, :, 16], z.amax(2)], 1))""",
    ),
    2,
)
_byte(
    "literal-style",
    "Single or double quote?",
    "Infer the byte immediately before this window. Was it a single quote or a double quote?",
    "A character convolution can recognize repeated quote runs, while pooling across the context also captures other delimiters.",
    _reader(
        """self.conv = nn.Sequential(nn.Conv1d(16, 48, 3), nn.GELU())
self.head = nn.Linear(96, 2)""",
        """z = self.conv(h.transpose(1, 2))
return self.head(torch.cat([z.mean(2), z.amax(2)], 1))""",
    ),
    2,
)
_byte(
    "letter-case",
    "Capitalization in code and prose",
    "Recover lowercase s versus uppercase S missing between two 12-byte fragments of code or prose.",
    "Learn distinct temporal filters per embedding channel to detect the start of a word.",
    _reader(
        """self.filters = nn.Conv1d(16, 48, 6, groups=16)
self.head = nn.Sequential(nn.GELU(), nn.Linear(48, 2))""",
        "return self.head(self.filters(h[:, 9:15].transpose(1, 2)).squeeze(2))",
    ),
    2,
)
_byte(
    "call-or-index",
    "Parenthesis or square bracket?",
    "Predict the next byte. Distinguish an opening parenthesis from an opening square bracket.",
    "A recurrent suffix encoder can distinguish punctuation attached to identifiers from brackets in prose.",
    _reader(
        """self.encoder = nn.GRU(16, 24, batch_first=True)
self.head = nn.Linear(40, 2)""",
        """z = self.encoder(h)[1][0]
return self.head(torch.cat([z, h.mean(1)], 1))""",
    ),
    2,
)
_byte(
    "operator-end",
    "Assignment or expression close?",
    "Predict the next byte. Discriminate an equals sign from a closing parenthesis.",
    "Let the last token query the preceding window and retain its own identity via a direct path.",
    _reader(
        """self.att = nn.MultiheadAttention(16, 2, batch_first=True)
self.head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))""",
        """q = h[:, -1:]
z = self.att(q, h, h, need_weights=False)[0]
return self.head(torch.cat([q, z], 2).squeeze(1))""",
    ),
    2,
)

# Generative recommendation. Replay from one event, or compose attributes
# from different events. Explicitly normalize both decoder stages.
_gr = _register(
    "gr",
    "Synthetic two-token catalog sessions with noisy behavioral signals.",
    "A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.",
    "Rank the next item from 12 chronological events. Each contains a group one-hot, slot "
    "one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log "
    "probabilities in group-major order for 8 groups and 8 slots per group.",
    "ndcg@10",
    SessionReader,
)


def _sessions(task, split, rng, n):
    codes = rng.integers(8, size=(n, 12, 2))
    signals = rng.normal(size=(n, 12, 4))
    if split == "test":
        signals[:, :, 2] += 0.8
    d, s, e, p = signals.transpose(2, 0, 1)
    a = np.arange(n)
    if task.slug == "return-window":
        value = s + 0.45 * np.arange(12)
    elif task.slug == "price-fit":
        value = d - 1.6 * abs(p)
    elif task.slug == "organic-click":
        value = d - e + 0.5 * s
    elif task.slug == "intent-blend":
        value = s
    elif task.slug == "comeback":
        value = d + 1.6 * (codes[:, :, 0] == codes[:, -1:, 0])
        value[:, -1] = -np.inf
    elif task.slug == "follow-through":
        value = np.column_stack((np.zeros(n), d[:, :-1])) + 0.4 * s
    else:
        value = d * s + 0.3 * d
    idx = (value + rng.normal(0, 0.28, d.shape)).argmax(1)
    g, slot = codes[a, idx].T
    if task.slug == "intent-blend":
        slot = codes[a, d.argmax(1), 1]
    y = np.where(rng.random(n) < 0.05, rng.integers(64, size=n), g * 8 + slot)
    return np.concatenate([np.eye(8)[codes].reshape(n, 12, 16), signals], 2), y


def _pointer(layers, attention, compose=False):
    decode = (
        """a, b = w.softmax(1).unbind(2)
joint = (a[:, None] @ g).transpose(1, 2) @ (b[:, None] @ s)"""
        if compose
        else "joint = (w.softmax(1) * g).transpose(1, 2) @ s"
    )
    return _model(
        layers,
        """g, s, u = x.split((8, 8, 4), dim=2)
"""
        + attention
        + "\n"
        + decode
        + """
p = joint + 0.001
group = p.sum(2).log().log_softmax(1)
slot = p.log().log_softmax(2)
return (group.unsqueeze(2) + slot).flatten(1)""",
    )


_gr(
    "return-window",
    "Revisiting items after a session",
    "Recent interactions often displace older favorites. Preserve evidence about which items were viewed together with each signal.",
    "Learn a position bias and a content score for each event, then redistribute mass to observed IDs.",
    _pointer(
        """self.age = nn.Parameter(torch.zeros(1, 12, 1))
self.score = nn.Linear(4, 1)""",
        "w = self.score(u) + 4 * self.age",
    ),
)
_gr(
    "price-fit",
    "Reorders with a preferred price range",
    "The highest dwell item may fall outside the user's price band. Prices are centered on the user's usual basket.",
    "A hidden nonlinear scorer can learn two-sided price preferences before copying an item.",
    _pointer(
        "self.score = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))",
        "w = self.score(u)",
    ),
)
_gr(
    "organic-click",
    "Correcting exposure in repeat consumption",
    "High placement can increase observed dwell while organic interest better predicts a return.",
    "A shared linear utility model can discount exposure before aggregating repeated group-slot pairs.",
    _pointer("self.score = nn.Linear(4, 1, bias=False)", "w = 3 * self.score(u)"),
)
_gr(
    "intent-blend",
    "Combining complementary intents",
    "A user may prefer the category of one item and the variant of another. Previously unseen pairs are possible.",
    "Use separate attention distributions to retrieve categories and variants from different events.",
    _pointer(
        "self.keys = nn.Sequential(nn.Linear(4, 24), nn.Tanh(), nn.Linear(24, 2))",
        "w = self.keys(u)",
        True,
    ),
)
_gr(
    "comeback",
    "Retrieving older choices within a category",
    "The latest browse event signals a change of focus. Predict which earlier item the user will reconsider.",
    "A dot-product match with the latest group can modulate the learned utility of older events.",
    _pointer(
        """self.query = nn.Linear(8, 16, bias=False)
self.score = nn.Linear(4, 1)""",
        """q = self.query(g)
w = (q[:, :-1] * q[:, -1:]).sum(2, keepdim=True) + 2 * self.score(u[:, :-1])
g, s = g[:, :-1], s[:, :-1]""",
    ),
)
_gr(
    "follow-through",
    "Inferring downstream interest",
    "Engagement can continue into the page following a productive visit. Recover the downstream item.",
    "A causal two-event convolution can associate preceding engagement with the current ID.",
    _pointer(
        "self.conv = nn.Sequential(nn.Conv1d(4, 16, 2), nn.GELU(), nn.Conv1d(16, 1, 1))",
        "w = self.conv(torch.nn.functional.pad(u.transpose(1, 2), (1, 0))).transpose(1, 2)",
    ),
)
_gr(
    "coupled-signals",
    "When engagement changes the meaning of a rating",
    "Satisfaction and dwell are standardized relative to the user. A strong deviation in one changes how to interpret the other.",
    "A bilinear scoring layer can condition the direction of one signal on the other before retrieval.",
    _pointer(
        "self.score = nn.Bilinear(4, 4, 1, bias=False)\nself.skip = nn.Linear(4, 1)",
        "w = self.score(u, u) + self.skip(u)",
    ),
)


# Contextual ranking. A single stochastic winner per slate.
_rank = _register(
    "dnn",
    "Simulated choice sets with Gaussian features and additive utility noise.",
    "Feature scales increase by 30% in held-out slates.",
    "Score 16 alternatives per query. Each row has four query coordinates followed by four "
    "item coordinates. Return one logit per row in input order.",
    "ndcg@10",
    PointRanker,
)


def _slates(task, split, rng, n):
    scale = 1.3 if split == "test" else 1
    a = rng.normal(size=(n, 16, 4)) * scale
    q = rng.normal(size=(n, 1, 4)) * scale
    if task.slug == "compatibility":
        v = (q * a).sum(2)
    elif task.slug == "substitutes":
        v = -abs(q - a).sum(2)
    elif task.slug == "distinctiveness":
        v = np.linalg.norm(a - a.mean(1, keepdims=True), axis=2)
    elif task.slug == "scarcity":
        v = -abs(a - a.max(1, keepdims=True)).min(2) + 0.35 * a.mean(2)
    elif task.slug == "veto":
        v = (a - q).min(2)
    elif task.slug == "catalog-center":
        v = -np.linalg.norm(a[:, :, None] - a[:, None, :], axis=3).mean(2)
    else:
        v = (a * q).max(2)
    return np.concatenate([np.broadcast_to(q, a.shape), a], 2), (
        v + rng.normal(0, 0.12, v.shape)
    ).argmax(1)


def _ranker(features, dim=4):
    return _model(
        f"self.head = nn.Sequential(nn.Linear({dim}, 24), nn.GELU(), nn.Linear(24, 1))",
        "q, a = x.chunk(2, 2)\n" + features + "\nreturn self.head(z).squeeze(2)",
    )


_rank(
    "compatibility",
    "Matching latent preferences",
    "Preferences are signed and vary by query. A high attribute can help one user and hurt another.",
    "A feature cross allows different users to reverse the ordering along each axis.",
    _ranker("z = q * a"),
)
_rank(
    "substitutes",
    "Finding substitutes with similar attributes",
    "Users provide preferred levels. Overshooting a preference can be as costly as falling short.",
    "Represent signed and unsigned differences so the scorer can generalize across target levels.",
    _ranker("z = torch.cat([a - q, (a - q).abs()], 2)", 8),
)
_rank(
    "distinctiveness",
    "Standing out in a crowded slate",
    "An atypical option may win even if none of its attributes is unusual across the catalog.",
    "A pooled context supplies the local origin. Squared deviations retain magnitude.",
    _ranker("z = (a - a.mean(1, keepdim=True)).square()"),
)
_rank(
    "scarcity",
    "Ranking options with rare strengths",
    "A leading attribute matters most when the rest of the slate lacks a comparable option. Overall quality still matters.",
    "Compare each feature to the slate maximum and summarize the best relative position alongside raw attributes.",
    _ranker(
        """gap = a - a.amax(1, keepdim=True)
z = torch.cat([gap.amax(2, keepdim=True), a], 2)""",
        5,
    ),
)
_rank(
    "veto",
    "Ranking with multiple requirements",
    "Each query coordinate expresses a soft requirement. One major shortfall can disqualify an item.",
    "A shared encoder over pairs of query and item attributes can pool the strongest objection to each item.",
    _model(
        """self.pair = nn.Sequential(nn.Linear(2, 24), nn.GELU())
self.out = nn.Linear(24, 1)""",
        """q, a = x.chunk(2, 2)
z = self.pair(torch.stack([q, a], 3))
return self.out(z.amax(2)).squeeze(2)""",
    ),
)
_rank(
    "catalog-center",
    "Choosing a representative option",
    "Predict the item a group picks as representative of the alternatives. Individual query preferences can be irrelevant to group consensus.",
    "Average learned comparisons to every other item, allowing an item close to many peers to rank highly.",
    _model(
        "self.pair = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))",
        """a = x[:, :, 4:]
diff = a[:, :, None] - a[:, None, :]
return self.pair(diff).mean(2).squeeze(2)""",
    ),
)
_rank(
    "specialist",
    "Retrieving specialists for multi-interest queries",
    "A match with one strong preference can outweigh mediocre agreement elsewhere.",
    "Pool axis-specific interactions after a shared nonlinear projection to preserve exceptional matches.",
    _model(
        """self.proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())
self.out = nn.Linear(16, 1)""",
        """q, a = x.chunk(2, 2)
return self.out(self.proj((q * a).unsqueeze(3)).amax(2)).squeeze(2)""",
    ),
)

# Permutation-invariant sensor bags.
_bag = _register(
    "sets",
    "Simulated arrays of independent sensor reports with Gaussian measurement noise.",
    "The number of active sensors increases from 10 to 16 on test.",
    "Each unordered row contains two coordinates, a measured value and a confidence logit. "
    "Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance.",
    "rmse",
    SetReader,
)


def _sensors(task, split, rng, n):
    x = rng.normal(size=(n, 16 if split == "test" else 10, 4))
    a, b, v, c = x.transpose(2, 0, 1)
    if task.slug == "peak-load":
        y = v.max(1)
    elif task.slug == "range":
        y = v.max(1) - v.min(1)
    elif task.slug == "consensus":
        w = np.exp(2 * c)
        y = (v * w).sum(1) / w.sum(1)
    elif task.slug == "gradient":
        y = ((a - a.mean(1, keepdims=True)) * v).mean(1)
    elif task.slug == "outlier-rejection":
        y = np.median(v, axis=1)
    elif task.slug == "locality":
        r = (a[:, :, None] - a[:, None]) ** 2 + (b[:, :, None] - b[:, None]) ** 2
        w = np.exp(-r) * (1 - np.eye(x.shape[1]))
        y = (w * v[:, :, None]).sum((1, 2)) / w.sum((1, 2))
    else:
        y = np.std(v, axis=1)
    return x, y + rng.normal(0, 0.035, n)


def _reg(inputs, features):
    return _model(
        f"self.head = nn.Sequential(nn.Linear({inputs}, 32), nn.GELU(), nn.Linear(32, 1))",
        features + "\nreturn self.head(z)",
    )


_bag(
    "peak-load",
    "Peak load across sensors",
    "Estimate the highest instantaneous load despite noisy readout.",
    "Max pooling over a learned projection preserves rare large activations.",
    _model(
        "self.proj = nn.Linear(4, 32)\nself.out = nn.Linear(32, 1)",
        "return self.out(self.proj(x).amax(1))",
    ),
)
_bag(
    "range",
    "Excursion of a distributed signal",
    "Predict the span of observed values for each array.",
    "Pool both extremes per input channel to retain unusually low and high reports simultaneously.",
    _reg(8, "z = torch.cat([x.amin(1), x.amax(1)], 1)"),
)
_bag(
    "consensus",
    "Confidence-aware sensor fusion",
    "Predict an array consensus when sensor reliability varies by observation.",
    "Normalize learned reliability scores across sensors to gate their value contributions.",
    _model(
        "self.gate = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 1))\nself.read = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 1))",
        "return ((3 * self.gate(x)).softmax(1) * self.read(x)).sum(1)",
    ),
)
_bag(
    "gradient",
    "Spatial trend estimation",
    "Estimate the strength and sign of horizontal association with the measurement.",
    "Pool centered feature interactions to isolate spatial covariance from offsets.",
    _reg(
        16,
        """h = x - x.mean(1, keepdim=True)
z = (h.transpose(1, 2) @ h / x.shape[1]).flatten(1)""",
    ),
)
_bag(
    "outlier-rejection",
    "Robust central tendency",
    "Estimate a typical measurement while limiting the influence of extreme sensor reports.",
    "Learn a position-dependent filter on order statistics. Adaptive pooling handles varying bag sizes.",
    _reg(
        20,
        """ordered = x.sort(1).values.transpose(1, 2)
z = torch.nn.functional.adaptive_avg_pool1d(ordered, 5).flatten(1)""",
    ),
)
_bag(
    "locality",
    "Consensus in densely sampled regions",
    "Estimate average signal near clusters of sensors. Isolated reports are less representative.",
    "Learn pairwise spatial affinities and pool node signals according to the neighborhood support they receive.",
    _model(
        """self.kernel = nn.Sequential(nn.Linear(2, 12), nn.GELU(), nn.Linear(12, 1))
self.read = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 1))""",
        """p = x[:, :, :2]
w = self.kernel((p[:, :, None] - p[:, None]).abs()).squeeze(3)
mask = torch.eye(x.shape[1], device=x.device, dtype=torch.bool)
w = w.masked_fill(mask, -torch.inf).flatten(1).softmax(1).reshape_as(w)
return (w.sum(2, keepdim=True) * self.read(x)).sum(1)""",
    ),
)
_bag(
    "dispersion",
    "Detecting disagreement",
    "Predict the spread of measurements around the local array mean.",
    "Channel-wise moments capture heterogeneity that can disappear from a mean embedding.",
    _reg(8, "z = torch.cat([x.mean(1), x.std(1)], 1)"),
)


_time = _register(
    "temporal",
    "Synthetic two-channel sampled traces with noisy scalar response.",
    "Longer-range drift increases on test. Measurement noise remains fixed.",
    "Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1).",
    "rmse",
    DenseReader,
)


def _series(task, split, rng, n):
    x = rng.normal(size=(n, 24, 2))
    x += (
        rng.normal(size=(n, 1, 2))
        * np.linspace(0, 0.6 if split == "test" else 0.25, 24)[None, :, None]
    )
    a, b = x.transpose(2, 0, 1)
    if task.slug == "shock":
        y = np.diff(a, axis=1).max(1)
    elif task.slug == "resonance":
        y = np.abs(np.fft.rfft(a)[:, 4]) / np.sqrt(24)
    elif task.slug == "delayed-response":
        y = (b[:, 3:] * a[:, :-3]).mean(1)
    elif task.slug == "energy-decay":
        y = (np.square(a) * np.geomspace(0.01, 1, 24)).sum(1) / 6
    elif task.slug == "burst-count":
        y = (a[:, 1:] * a[:, :-1] < 0).sum(1) / 4
    elif task.slug == "cycle-extremes":
        y = a.reshape(n, 4, 6).max(2).mean(1)
    else:
        y = np.maximum.accumulate(a, 1).mean(1)
    return x, y + rng.normal(0, 0.035, n)


def _trace(slug, title, problem, hypothesis, model):
    _time(slug, title, problem, hypothesis, model, 48, 1)


_trace(
    "shock",
    "Transient surge detection",
    "Estimate the strongest upward jump in channel one.",
    "A two-tap convolution detects edges at arbitrary times before peak pooling.",
    _model(
        "self.conv = nn.Conv1d(2, 24, 2)\nself.out = nn.Linear(24, 1)",
        "return self.out(self.conv(x.transpose(1, 2)).amax(2))",
    ),
)
_trace(
    "resonance",
    "Phase-robust vibration monitoring",
    "Predict vibration strength near a six-sample period in the first channel.",
    "Magnitude spectra expose periodic energy irrespective of phase. A learned readout can select the relevant band.",
    _reg(26, "z = torch.fft.rfft(x, dim=1, norm='ortho').abs().flatten(1)"),
)
_trace(
    "delayed-response",
    "Lagged propagation between channels",
    "Estimate whether changes in the second signal track earlier values of the first.",
    "A bank of lagged products exposes candidate transmission delays for a linear readout.",
    _model(
        "self.out = nn.Linear(8, 1, bias=False)",
        """corr = [(x[:, :-i, 0] * x[:, i:, 1]).mean(1) for i in range(1, 9)]
return self.out(torch.stack(corr, 1))""",
    ),
)
_trace(
    "energy-decay",
    "Estimating residual energy",
    "Estimate accumulated energy from channel one when older samples gradually lose influence.",
    "Position-dependent weights on squared amplitudes can learn the decay envelope.",
    _reg(48, "z = x.square().flatten(1)"),
)
_trace(
    "burst-count",
    "Oscillation rate from short traces",
    "Estimate the number of crossings through zero on the first channel per six samples.",
    "A saturating input nonlinearity reduces sensitivity to amplitude before a learned local detector.",
    _model(
        """self.conv = nn.Sequential(nn.Conv1d(2, 32, 2), nn.GELU())
self.out = nn.Linear(32, 1)""",
        "return self.out(self.conv(torch.tanh(5 * x).transpose(1, 2)).mean(2))",
    ),
)
_trace(
    "cycle-extremes",
    "Intensity across machine cycles",
    "Estimate average peak intensity on channel one over four equal machine cycles.",
    "Non-overlapping temporal pooling prevents one large cycle from masking the other cycles.",
    _reg(8, "z = torch.nn.functional.max_pool1d(x.transpose(1, 2), 6).flatten(1)"),
)
_trace(
    "running-record",
    "Persistence of record values",
    "Predict sustained severity when a monitor retains the strongest first-channel observation so far.",
    "A cumulative pooling path retains early peaks through the remaining time steps.",
    _model(
        "self.embed = nn.Linear(2, 32)\nself.out = nn.Linear(32, 1)",
        "return self.out(self.embed(x).cummax(1).values.mean(1))",
    ),
)


_table = _register(
    "tabular",
    "Synthetic standardized process features with independent additive outcome noise.",
    "Held-out feature magnitudes increase by 20%.",
    "Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction.",
    "rmse",
    DenseReader,
)


def _panels(task, split, rng, n):
    x = rng.normal(size=(n, 16)) * (1.2 if split == "test" else 1)
    a, b, c, d = x.reshape(n, 4, 4).transpose(1, 0, 2)
    if task.slug == "panel-match":
        y = (a * b - c * d).sum(1) / 3
    elif task.slug == "phase-lock":
        y = np.cos(3 * a).mean(1)
    elif task.slug == "load-zone":
        y = np.where(a[:, 0] > 0, b.sum(1), c.sum(1)) / 2
    elif task.slug == "shared-response":
        y = np.tanh(a * b + c - d).sum(1) / 2
    elif task.slug == "risk-band":
        y = ((x > 0.5) & (x < 1.5)).sum(1) / 4
    elif task.slug == "relative-order":
        y = (a > b).mean(1)
    else:
        y = np.linalg.norm(a, axis=1) / (1 + np.linalg.norm(b, axis=1))
    return x, y + rng.normal(0, 0.035, n)


def _row(slug, title, problem, hypothesis, model):
    _table(slug, title, problem, hypothesis, model, 16, 1)


_row(
    "panel-match",
    "Coupled panels with opposing effects",
    "Predict a net response driven by alignment between pairs of panels.",
    "A bilinear path exposes interactions between corresponding coordinates with a small linear readout.",
    _reg(8, "z = (x.reshape(-1, 2, 2, 4).prod(2)).flatten(1)"),
)
_row(
    "phase-lock",
    "Periodic actuator response",
    "Predict a repeated response as settings on the first panel move through multiple cycles.",
    "A periodic feature bank gives the regressor a way to express non-monotonic responses.",
    _reg(
        32,
        """phase = x[:, :4, None] * torch.arange(1, 5, device=x.device)
z = torch.cat([phase.sin(), phase.cos()], 2).flatten(1)""",
    ),
)
_row(
    "load-zone",
    "Operating regimes with separate transfer functions",
    "The first panel contains mode indicators. Which downstream readings matter depends on operating mode.",
    "Route each example to a mixture of affine experts using the control panel as a gate.",
    _model(
        """self.gate = nn.Sequential(nn.Linear(4, 32), nn.Linear(32, 4))
self.experts = nn.Sequential(nn.Linear(16, 48), nn.Linear(48, 4))""",
        "return ((4 * self.gate(x[:, :4])).softmax(1) * self.experts(x)).sum(1, keepdim=True)",
    ),
)
_row(
    "shared-response",
    "Calibrating repeated sensing elements",
    "Corresponding locations on each panel describe one sensing element. Combine the responses of all four elements.",
    "Tie a nonlinear calibration network across locations to share evidence about the response curve.",
    _model(
        "self.local = nn.Sequential(nn.Linear(4, 48), nn.Tanh(), nn.Linear(48, 1))",
        "return self.local(x.reshape(-1, 4, 4).transpose(1, 2)).sum(1)",
    ),
)
_row(
    "risk-band",
    "Exposure inside a narrow band",
    "Estimate the average number of measurements per panel inside a hazardous intermediate range.",
    "Threshold embeddings can approximate a band-pass response through learned combinations of soft steps.",
    _reg(
        13,
        """offsets = torch.linspace(-3, 3, 13, device=x.device)
z = torch.sigmoid(12 * (x.unsqueeze(2) - offsets)).sum(1)""",
    ),
)
_row(
    "relative-order",
    "Relative calibration drift",
    "Estimate the prevalence of positive deviations between matched sensors on panels one and two.",
    "Use a shared saturating comparison network over the corresponding readings.",
    _model(
        "self.out = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))",
        "return self.out(4 * (x[:, :4] - x[:, 4:8]).unsqueeze(2)).mean(1)",
    ),
)
_row(
    "normalized-load",
    "Scale-adjusted resource demand",
    "Predict demand when one panel measures utilization and a second measures available capacity.",
    "Per-panel magnitude summaries suppress coordinate orientation before nonlinear calibration.",
    _reg(4, "z = torch.linalg.vector_norm(x.reshape(-1, 4, 4), dim=2)"),
)


def data(task, split, seed):
    rng = np.random.default_rng(seed)
    n = 2048 if split == "train" else 768
    fn = {
        "slm": _bytes,
        "gr": _sessions,
        "dnn": _slates,
        "temporal": _series,
        "tabular": _panels,
        "sets": _sensors,
    }
    if task.family == "vision":
        x, y = _images(task, split, rng)
    else:
        x, y = fn[task.family](task, split, rng, n)
    if task.metric == "rmse" and y.ndim == 1:
        y = y[:, None]
    return (
        torch.as_tensor(x, dtype=torch.long if task.family == "slm" else torch.float32),
        torch.as_tensor(
            y, dtype=torch.float32 if task.metric == "rmse" else torch.long
        ),
    )


# Real handwriting. Generate corruptions only after partitioning originals.
_image = _register(
    "vision",
    "UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via "
    "sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.",
    "Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).",
    "Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order.",
    "rmse",
    DenseReader,
)


def _images(task, split, rng):
    originals, _ = _digit_splits()[split]
    clean = originals[rng.permutation(len(originals))]
    x = clean.copy()
    y = clean
    if task.slug == "salt":
        mask = rng.random(x.shape) < 0.20
        x[mask] = rng.integers(2, size=mask.sum())
    elif task.slug == "interlace":
        x[:, :, 1::2] = 0
    elif task.slug == "multiple-exposure":
        x = np.concatenate(
            [x + rng.normal(0, s, x.shape) for s in (0.25, 0.45, 0.3)], 1
        )
    elif task.slug == "upsample":
        pooled = x.reshape(-1, 1, 4, 2, 4, 2).mean((3, 5))
        x = np.repeat(np.repeat(pooled, 2, axis=2), 2, axis=3)
    elif task.slug == "line-art":
        padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
        y = (x > 0.4) & (patches.min((4, 5)) < 0.2)
    elif task.slug == "horizontal-blur":
        x = 0.5 * x + 0.25 * (np.roll(x, 1, 3) + np.roll(x, -1, 3))
    elif task.slug == "occluded":
        mask = np.ones_like(x)
        for row in mask:
            i, j = rng.integers(6, size=2)
            row[:, i : i + 3, j : j + 3] = 0
        x = np.concatenate([x * mask, mask], 1)
    elif task.slug == "contrast":
        x = x * rng.uniform(0.35, 1.25, (len(x), 1, 1, 1)) + rng.uniform(
            -0.3, 0.3, (len(x), 1, 1, 1)
        )
    else:
        raise ValueError(task.slug)
    if split == "test":
        x = x + rng.normal(0, 0.04, x.shape)
    return x, y.reshape(len(x), 64)


def _restore(layers, output="self.net(x)"):
    return _model(
        f"self.net = nn.Sequential({layers})", f"return ({output}).flatten(1)"
    )


def _hybrid(layers):
    return _model(
        f"""self.net = nn.Sequential({layers})
self.global_path = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))""",
        "return self.net(x).flatten(1) + self.global_path(x)",
    )


_image(
    "salt",
    "Removing impulse corruption",
    "Reconstruct the original scan after approximately one in five pixels is replaced by a random extreme value.",
    "Combine a convolutional detector for isolated impulses with a global reconstruction path for stroke shape.",
    _hybrid(
        "nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1)"
    ),
    64,
    64,
)
_image(
    "interlace",
    "Reconstructing interlaced scans",
    "Only even-numbered rows (starting with row zero) were read. Restore the entire scan.",
    "Supplement a global projection with anisotropic kernels to interpolate vertically across retained lines.",
    _hybrid(
        "nn.Conv2d(1, 16, (5, 1), padding=(2, 0)), nn.ReLU(), nn.Conv2d(16, 1, 3, padding=1)",
    ),
    64,
    64,
)
_image(
    "multiple-exposure",
    "Fusing noisy exposures",
    "Recover one clean image from three aligned channels with different noise levels.",
    "A pointwise mixer can weight the scans before spatial denoising.",
    _restore(
        "nn.Conv2d(3, 8, 1), nn.Conv2d(8, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 3, padding=1)"
    ),
    192,
    64,
)
_image(
    "upsample",
    "Recovering fine detail from block averages",
    "Each two-by-two block was replaced by its mean. Predict the original full-resolution scan.",
    "Add four subpixel features per coarse location to a global shape estimate.",
    _hybrid(
        "nn.AvgPool2d(2), nn.Conv2d(1, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 4, 3, padding=1), nn.PixelShuffle(2)"
    ),
    64,
    64,
)
_image(
    "line-art",
    "Tracing the boundary of ink strokes",
    "Estimate the binary inner outline of the digit. Interior pixels and background are both negative.",
    "A small segmentation head with a sigmoid output bounds predictions while learning local edge patterns.",
    _restore(
        "nn.Conv2d(1, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, 1, 1), nn.Sigmoid()"
    ),
    64,
    64,
)
_image(
    "horizontal-blur",
    "Correcting directional motion blur",
    "Recover the original scan from an input with horizontal motion smear and periodic boundary effects.",
    "A residual horizontal filter can invert part of the smear without mixing rows.",
    _restore(
        "nn.Conv2d(1, 16, (1, 5), padding=(0, 2), padding_mode='circular'), nn.GELU(), nn.Conv2d(16, 1, 1)",
        "x + self.net(x)",
    ),
    64,
    64,
)
_image(
    "occluded",
    "Spatial completion using a validity map",
    "A square region is missing. Channels contain the masked image and a visibility indicator. Restore the complete scan.",
    "Combine local and dilated kernels to bridge gaps, then gate the reconstruction with observed visibility.",
    _restore(
        "nn.Conv2d(2, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, dilation=2, padding=2), nn.GELU(), nn.Conv2d(16, 1, 1)",
        "x[:, :1] + (1 - x[:, 1:]) * self.net(x)",
    ),
    128,
    64,
)
_image(
    "contrast",
    "Stabilizing variable illumination",
    "Recover original intensities from scans with unknown per-image offset and gain.",
    "Instance normalization removes image-wide exposure variation before local intensity calibration.",
    _restore(
        "nn.InstanceNorm2d(1), nn.Conv2d(1, 16, 1), nn.GELU(), nn.Conv2d(16, 1, 1)"
    ),
    64,
    64,
)
