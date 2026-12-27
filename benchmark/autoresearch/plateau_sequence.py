"""Plateau language and two-token catalog experiments with overlapping predictive cues."""

import io
import keyword
import tokenize
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .spec import Task

# Whole modules, partitioned before extracting any prefixes.
MODULES = {
    "train": ("ensemble/_gb", "neighbors/_base", "utils/validation", "svm/_base"),
    "val": (
        "mixture/_gaussian_mixture",
        "linear_model/_base",
        "manifold/_t_sne",
        "datasets/_base",
    ),
    "test": (
        "feature_selection/_base",
        "cluster/_dbscan",
        "model_selection/_split",
        "metrics/pairwise",
    ),
}
_SOURCE = (
    "Python token streams from 12 scikit-learn 1.8.0 modules listed in plateau_sequence.py."
)
_PACKAGE_SHIFT = (
    "Transfer to feature selection, density clustering, splitters and pairwise metrics. "
    "Files are disjoint. Normalized prefixes can recur."
)


def _slm(slug, title, problem, source, shift, perf=False):
    mixers = ("conv3", "dilated", "attention", "gru")
    if slug == "dialect":
        # Start with content-based attention rather than an explicitly local kernel.
        mixers = ("attention", "conv3", "dilated", "gru")
    readouts = ("mean", "last", "query") if perf else ("last", "mean", "query")
    return Task(
        slug,
        "plateau",
        "slm",
        title,
        problem + " Use exactly the supplied 16-symbol prefix and one learned decoder.",
        source,
        shift,
        "nll",
        {
            "mixer": mixers,
            "readout": readouts,
            "width": ("24", "16", "10"),
            "position": ("none", "learned"),
            "head": ("linear", "residual"),
        },
        track="perf" if perf else "quality",
        steps=80,
        lr=0.006,
    )


def _gr(slug, title, problem, source, shift, perf=False):
    return Task(
        slug,
        "plateau",
        "gr",
        title,
        problem + " Each of twelve events carries group, slot, context signal and age, "
        "oldest first. Predict a group and then a conditional slot. Rank all 64 items.",
        "Simulated event histories. " + source,
        shift,
        "ndcg@10",
        {
            "events": ("add", "gated", "pair", "cross"),
            "summary": ("average", "recent", "attention", "signed"),
            "slots": ("local", "shared", "factorized"),
            "width": ("24", "16", "10"),
        },
        track="perf" if perf else "quality",
        steps=96,
        lr=0.008,
    )


TASKS = [
    _slm(
        "operator",
        "Which operator family follows a code prefix?",
        "A completion system is told an operator comes next. Predict one of six families "
        "from normalized Python tokens. Identifiers and literals have lost their spelling. "
        "Classes are opening, closing, punctuation, assignment, comparison and other.",
        _SOURCE,
        _PACKAGE_SHIFT,
    ),
    _slm(
        "statement",
        "What kind of statement follows a line boundary?",
        "After a completed Python statement, predict how the next one begins. Classes "
        "are definition or import, control flow, exit or yield, identifier and other. "
        "The prefix retains earlier logical line boundaries and erases identifier spelling.",
        _SOURCE,
        _PACKAGE_SHIFT,
    ),
    _slm(
        "agreement",
        "Can the decoder resist intervening noun phrases?",
        "Predict a four-way verb ending. The governing noun and intervening nouns each "
        "carry inflectional information. A phrase introducer indicates grammatical role. "
        "Surface forms sometimes disagree with the intended ending.",
        "Synthetic agreement grammar with a subject, modifiers, distractors and lexical noise.",
        "More competing noun phrases intervene before the verb.",
    ),
    _slm(
        "dialect",
        "How long should a decoder trust a local dialect?",
        "A bilingual stream switches between two styles. Within a style, each word "
        "has a preferred successor. Estimate the next-word distribution over eight words. "
        "Both styles use exactly the same vocabulary.",
        "Synthetic switching Markov chain with opposing transition directions and occasional jumps.",
        "Shorter stretches of one dialect increase the chance that old transitions mislead.",
    ),
    _slm(
        "dialogue",
        "How compact can a decoder for a shared conversation be?",
        "Four speakers take turns sending one of four response types. Each speaker "
        "has a persistent but imperfect preference. A final speaker token announces "
        "whose response comes next. Predict the next response type.",
        "Synthetic speaker and response pairs with per-conversation preferences and a channel header.",
        "The requested speaker participates in fewer turns and other speakers repeat more often.",
        perf=True,
    ),
    _gr(
        "accessory",
        "Can a decoder distinguish purchases from gift browsing?",
        "An order for a device often leads to a compatible accessory. A context score "
        "indicates how likely each event was a purchase. Recent browsing may be unrelated. "
        "A slot describes a compatibility standard shared across groups.",
        "A device purchase predicts a complementary category, with exploratory clicks before and after.",
        "Gift browsing lasts longer after the device purchase.",
    ),
    _gr(
        "refill",
        "Which item is approaching its replacement interval?",
        "The context signal is an estimated service interval. Age and interval use the "
        "same time unit. Predict the item due for replacement among competing service requests.",
        "Twelve distinct service records with noisy lifetimes and stochastic replacement near expiry.",
        "Equipment is older and has longer service intervals.",
    ),
    _gr(
        "dislikes",
        "Can the next-item model exploit explicit negative feedback?",
        "Signed feedback accompanies each item. The most frequently displayed products "
        "can attract negative reactions. Predict the next product a customer will choose.",
        "Mixtures of liked, rejected and exploratory exposures with noisy feedback and independent substitutions.",
        "Rejected items occupy a larger fraction of recent impressions.",
    ),
    _gr(
        "alternation",
        "Which content stream will resume after a channel switch?",
        "A reader follows two serials on alternating channels. The signal records channel "
        "membership relative to the requested channel. The reader advances within a series "
        "but sometimes rereads. Use channel and order to predict the next installment.",
        "Two interleaved cyclic eight-part serials with skipped visits and rereads.",
        "The other serial runs for longer before the reader switches back.",
    ),
    _gr(
        "household",
        "How small can a shared television recommender be?",
        "A household shares a screen. The signal is an estimate of whether the current "
        "viewer was present at each historical event. Genres and subgenres both matter. "
        "Choose a compact conditional decoder without losing ranking quality.",
        "Three viewers with independently sampled preferences and imperfect presence estimates.",
        "The presence signal becomes noisier and viewing histories are less balanced.",
        perf=True,
    ),
]


def _operator(s):
    for index, group in enumerate(
        (
            ("(", "[", "{"),
            (")", "]", "}"),
            (".", ",", ":", ";"),
            ("=", "+=", "-=", "*=", "/=", ":="),
            ("<", ">", "<=", ">=", "==", "!="),
        )
    ):
        if s in group:
            return index
    return 5


def _start(s):
    if s in ("class", "def", "import", "from"):
        return 0
    if s in ("if", "else", "elif", "while", "for", "try", "except", "with", "finally"):
        return 1
    if s in ("return", "raise", "yield", "break", "continue"):
        return 2
    return 3 if s.isidentifier() and not keyword.iskeyword(s) else 4


@lru_cache(maxsize=3)
def _code(split):
    import sklearn

    samples = {"operator": [], "statement": []}
    for module in MODULES[split]:
        src = Path(sklearn.__file__).parent / (module + ".py")
        history = []
        for t in tokenize.generate_tokens(
            io.StringIO(src.read_text(encoding="utf8")).readline
        ):
            if t.type == tokenize.NAME:
                code = 1 + _start(t.string)
            elif t.type == tokenize.OP:
                code = 6 + _operator(t.string)
            elif t.type in (tokenize.STRING, tokenize.NUMBER):
                code = 12
            elif t.type == tokenize.NEWLINE:
                code = 13
            else:
                continue
            # Commit the target only after copying its preceding context.
            if len(history) >= 16:
                if t.type == tokenize.OP:
                    samples["operator"].append(history[-16:] + [_operator(t.string)])
                if history[-1] == 13:
                    samples["statement"].append(history[-16:] + [_start(t.string)])
            history.append(code)
    return {name: np.array(values, dtype=np.int64) for name, values in samples.items()}


def _prefix(slug, split, rng, n):
    shift = split == "test"
    if slug in ("operator", "statement"):
        pool = _code(split)[slug]
        rows = pool[rng.choice(len(pool), size=min(n, len(pool)), replace=False)]
        return rows[:, :-1].copy(), rows[:, -1].copy()
    row = np.arange(n)
    if slug == "agreement":
        # Each phrase has an introducer and a marked noun. Free filler surrounds them.
        x = rng.integers(0, 6, (n, 16))
        order = rng.random((n, 8)).argsort(axis=1)
        noun = rng.integers(4, size=n)
        start = rng.integers(0, 3 if shift else 5, n)
        x[row, 2 * start] = 6
        x[row, 2 * start + 1] = 8 + noun
        others = order[order != start[:, None]].reshape(n, 7)
        others = others[:, : 5 if shift else 2]
        x[row[:, None], 2 * others] = 7
        x[row[:, None], 2 * others + 1] = rng.integers(8, 12, others.shape)
        return x, np.where(rng.random(n) < 0.08, rng.integers(4, size=n), noun)
    if slug == "dialect":
        direction = rng.choice([-1, 1], size=n)
        x = rng.integers(8, size=(n, 17))
        for i in range(1, 17):
            direction[rng.random(n) < (0.22 if shift else 0.08)] *= -1
            x[:, i] = np.where(
                rng.random(n) < 0.12, x[:, i], (x[:, i - 1] + direction) % 8
            )
        return x[:, :16].copy(), x[:, -1].copy()
    if slug == "dialogue":
        pref = rng.integers(4, size=(n, 4))
        who = rng.integers(4, size=n)
        speakers = (who[:, None] + rng.integers(1, 4, (n, 7))) % 4
        speakers = np.where(
            rng.random(speakers.shape) < (0.3 if shift else 0.55),
            who[:, None],
            speakers,
        )
        answers = pref[row[:, None], speakers]
        x = np.empty((n, 16), dtype=np.int64)
        x[:, 0] = rng.integers(12, 16, n)
        x[:, 1:15:2] = speakers
        x[:, 2:15:2] = 4 + np.where(
            rng.random(answers.shape) < 0.2,
            rng.integers(4, size=answers.shape),
            answers,
        )
        x[:, 15] = who
        return x, np.where(rng.random(n) < 0.1, rng.integers(4, size=n), pref[row, who])
    raise ValueError(slug)


def _catalog(slug, rng, n, shift):
    shape = (n, 12)
    row = np.arange(n)
    pos = np.arange(12)[None, :]
    group, slot = rng.integers(8, size=(2, n, 1))
    age = rng.uniform(0, 1, shape)
    age.sort(axis=1)
    age = age[:, ::-1]
    if slug == "accessory":
        anchor = rng.integers(3 if shift else 7, 10 if shift else 12, size=(n, 1))
        purchase = pos == anchor
        signal = rng.uniform(0, 0.6, shape) + 0.8 * purchase
        g = np.where(
            purchase | (rng.random(shape) < 0.15), group, rng.integers(8, size=shape)
        )
        s = np.where(
            purchase | (rng.random(shape) < 0.18), slot, rng.integers(8, size=shape)
        )
        target = ((group[:, 0] + 1) % 8) * 8 + slot[:, 0]
    elif slug == "refill":
        items = rng.random((n, 64)).argsort(axis=1)[:, :12]
        g, s = items // 8, items % 8
        scale = 1.5 if shift else 1.0
        age = (age + 0.15) * scale
        interval = rng.uniform(0.35, 1.3, shape) * scale
        signal = interval * rng.uniform(0.92, 1.08, shape)
        urgency = -np.abs(age - interval) + rng.gumbel(0, 0.045, shape) * scale
        target = items[row, urgency.argmax(1)]
    elif slug == "dislikes":
        negative = rng.random(shape) < (0.58 if shift else 0.36)
        liked = (~negative) & (rng.random(shape) < 0.68)
        signal = liked.astype(float) - negative + rng.normal(0, 0.35, shape)
        alt_g = (group + rng.integers(1, 8, (n, 1))) % 8
        alt_s = (slot + rng.integers(1, 8, (n, 1))) % 8
        g = np.where(
            negative, alt_g, np.where(liked, group, rng.integers(8, size=shape))
        )
        s = np.where(
            negative, alt_s, np.where(liked, slot, rng.integers(8, size=shape))
        )
        s = np.where(rng.random(shape) < 0.24, rng.integers(8, size=shape), s)
        target = group[:, 0] * 8 + slot[:, 0]
    elif slug == "alternation":
        cut = rng.integers(6 if shift else 9, 10 if shift else 13, size=(n, 1))
        matched = (pos < cut) & (rng.random(shape) < 0.6)
        matched[row, cut[:, 0] - 1] = True
        signal = 2.0 * matched - 1
        g = np.where(matched, group, (group + rng.integers(1, 8, (n, 1))) % 8)
        advance = np.cumsum(matched & (rng.random(shape) > 0.18), axis=1)
        other = rng.integers(8, size=(n, 1)) + np.cumsum(~matched, axis=1)
        s = np.where(matched, slot + advance, other) % 8
        target = group[:, 0] * 8 + ((slot[:, 0] + advance[:, -1] + 1) % 8)
    elif slug == "household":
        viewer = rng.choice(3, shape, p=[0.3, 0.5, 0.2] if shift else [0.5, 0.25, 0.25])
        signal = (viewer == 0) + rng.normal(0, 0.45 if shift else 0.25, shape)
        prefs = rng.integers(64, size=(n, 3))
        ids = prefs[row[:, None], viewer]
        g = np.where(rng.random(shape) < 0.15, rng.integers(8, size=shape), ids // 8)
        s = np.where(rng.random(shape) < 0.25, rng.integers(8, size=shape), ids % 8)
        target = prefs[:, 0]
    else:
        raise ValueError(slug)
    x = np.stack([g, s, signal, age], axis=-1).astype(np.float32)
    return x, np.where(rng.random(n) < 0.07, rng.integers(64, size=n), target)


def data(task, split, seed):
    rng = np.random.default_rng(seed)
    n = {"train": 3072, "val": 768, "test": 1024}[split]
    if task.family == "slm":
        x, y = _prefix(task.slug, split, rng, n)
    else:
        x, y = _catalog(task.slug, rng, n, split == "test")
    return torch.from_numpy(x), torch.from_numpy(y).long()


# Participant model
class ContextDecoder(nn.Module):
    """Predict a single unobserved target from a fully observed prefix."""

    def __init__(self, task, config):
        super().__init__()
        outputs = {
            "operator": 6,
            "statement": 5,
            "dialect": 8,
            "agreement": 4,
            "dialogue": 4,
        }
        w = int(config["width"])
        self.emb = nn.Embedding(16, w)
        self.pos = (
            nn.Parameter(torch.randn(16, w) * 0.1)
            if config["position"] == "learned"
            else None
        )
        self.mixer = config["mixer"]
        if self.mixer == "gru":
            self.block = nn.GRU(w, w, batch_first=True)
        elif self.mixer == "attention":
            self.block = nn.Linear(w, w * 3)
        else:
            self.block = nn.Conv1d(w, w, 3, padding=1)
            if self.mixer == "dilated":
                self.outer = nn.Conv1d(w, w, 3, padding=2, dilation=2)
        self.mode = config["readout"]
        if self.mode == "query":
            self.query = nn.Linear(w, w)
        if config["head"] == "residual":
            self.residual = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
        self.out = nn.Linear(w, outputs[task.slug])

    def forward(self, tokens):
        x = self.emb(tokens)
        if self.pos is not None:
            x = x + self.pos
        if self.mixer == "gru":
            h = self.block(x)[0]
        elif self.mixer == "attention":
            q, k, v = self.block(x).chunk(3, dim=-1)
            weights = (q @ k.transpose(1, 2) / q.size(-1) ** 0.5).softmax(-1)
            h = x + weights @ v
        else:
            z = F.gelu(self.block(x.transpose(1, 2)))
            if self.mixer == "dilated":
                z = z + F.gelu(self.outer(z))
            h = x + z.transpose(1, 2)
        if self.mode == "last":
            result = h[:, -1]
        elif self.mode == "mean":
            result = h.mean(1)
        else:
            query = self.query(h[:, -1:])
            logits = (h * query).sum(-1) / h.size(-1) ** 0.5
            result = (logits.softmax(1).unsqueeze(-1) * h).sum(1)
        if hasattr(self, "residual"):
            result = result + self.residual(result)
        return self.out(result)


class EventDecoder(nn.Module):
    """Event representation, temporal aggregation and a conditional catalog decoder."""

    def __init__(self, config):
        super().__init__()
        w = int(config["width"])
        self.event = config["events"]
        self.group = nn.Embedding(8, w)
        self.slot = nn.Embedding(8, w)
        self.cues = nn.Linear(4 if self.event == "cross" else 2, w)
        if self.event == "pair":
            self.pair = nn.Embedding(64, w)
        self.summary = config["summary"]
        if self.summary in ("attention", "signed"):
            self.score = nn.Sequential(
                nn.Linear(w + 2, 12), nn.Tanh(), nn.Linear(12, 1)
            )
        self.coarse = nn.Linear(w, 8)
        self.mode = config["slots"]
        self.fine = nn.Linear(w, 64 if self.mode == "local" else 8)
        if self.mode == "shared":
            self.bias = nn.Parameter(torch.zeros(8, 8))
        elif self.mode == "factorized":
            self.context = nn.Linear(w, 8 * 4)
            self.codes = nn.Parameter(torch.randn(4, 8) * 0.2)

    def forward(self, x):
        g, s = x[:, :, :2].long().unbind(-1)
        meta = x[:, :, 2:]
        h = self.group(g) + self.slot(s)
        if self.event == "cross":
            signal, age = meta.unbind(-1)
            crossed = torch.stack(
                [signal, age, signal * age, (signal - age).abs()], dim=-1
            )
            cue = self.cues(crossed)
        else:
            cue = self.cues(meta)
        if self.event in ("gated", "cross"):
            h = h * (2 * torch.sigmoid(cue))
        else:
            h = h + cue
            if self.event == "pair":
                h = h + self.pair(g * 8 + s)
        if self.summary == "recent":
            h = h[:, -3:].mean(1)
        elif self.summary == "average":
            h = h.mean(1)
        else:
            logits = self.score(torch.cat([h, meta], dim=-1))
            if self.summary == "attention":
                weights = logits.softmax(1)
            else:
                weights = logits.tanh() / h.size(1) ** 0.5
            h = (h * weights).sum(1)
        group = self.coarse(h).log_softmax(-1)
        if self.mode == "local":
            slots = self.fine(h).view(-1, 8, 8)
        elif self.mode == "shared":
            slots = self.fine(h)[:, None, :] + self.bias
        else:
            slots = (
                self.fine(h)[:, None, :] + self.context(h).view(-1, 8, 4) @ self.codes
            )
        return (group[:, :, None] + slots.log_softmax(-1)).flatten(1)


def build(task, config):
    return (
        ContextDecoder(task, config) if task.family == "slm" else EventDecoder(config)
    )
