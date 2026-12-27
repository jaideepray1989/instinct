"""Small causal prediction models on source code and controlled sequence problems.

Every target is scored once from an observed prefix. No decoder ever receives the
target. The synthetic tasks isolate different demands on a model's memory.
"""

import io
import keyword
import tokenize
from functools import cache
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn

from .spec import Task

# Public file identities stay fixed. Draw contexts independently within each partition.
FILES = {
    "train": (
        "cluster/_kmeans",
        "ensemble/_forest",
        "linear_model/_ridge",
        "decomposition/_nmf",
    ),
    "val": (
        "cluster/_agglomerative",
        "ensemble/_bagging",
        "linear_model/_logistic",
        "decomposition/_pca",
    ),
    "test": (
        "metrics/_classification",
        "preprocessing/_data",
        "model_selection/_search",
        "tree/_classes",
    ),
}
CODE = {
    "byte": (
        "search",
        129,
        "How should a small decoder predict the next source byte?",
        "Predict the next byte from the last 24 bytes of Python source, including comments and whitespace. "
        "Bytes above 127 share one symbol. Compare recurrent, convolutional and attention layers.",
    ),
    "token-kind": (
        "search",
        6,
        "What context predicts the next Python token category?",
        "Given 24 observed token categories, predict the next category among name, keyword, literal, opening "
        "delimiter, closing delimiter and other operator. Preserve the coarse vocabulary and ignore comments.",
    ),
    "indent": (
        "search",
        3,
        "Can a compact head anticipate indentation changes?",
        "Read the last 24 bytes of one nonempty line. Predict whether indentation decreases, holds or "
        "increases on the next nonempty line. All three classes have equal weight in the supplied sample.",
    ),
    "call": (
        "transfer",
        2,
        "Can local syntax distinguish a call from a bare reference?",
        "At the end of a non-keyword identifier, predict whether the next significant token is an opening "
        "parenthesis. Use up to 24 bytes of this line through the name, left padded with zeros. The sample balances the two classes.",
    ),
    "suffix": (
        "transfer",
        26,
        "Can a small decoder transfer identifier morphology across packages?",
        "Predict the next lowercase letter within an identifier after observing at least three characters. "
        "Encode only its prefix, truncated on the left to 24 bytes and padded on the left with zeros.",
    ),
    "delimiter": (
        "transfer",
        3,
        "Which representation predicts how an expression closes?",
        "Given up to 24 bytes on this line before a closing delimiter, left padded with zeros, predict round, square or curly. "
        "Contexts end before the symbol. Each type contributes equally to the sample.",
    ),
}
# (suite, number of answers, question, task, shift)
MEMORY = {
    "lag": (
        "search",
        8,
        "Can a mixer recover a fixed-lag token?",
        "Predict the token six positions before the last one in a random sequence. Repetitions are allowed. "
        "Compare an explicit positional signal with an implicit recurrent clock.",
        "Independent symbol streams.",
    ),
    "marked": (
        "search",
        8,
        "How can a decoder copy the value following a marker?",
        "A single marker appears at a varying position among distractors. Recover the symbol immediately "
        "after it. The final symbol never carries the answer by construction.",
        "Fresh markers and independent distractors.",
    ),
    "motif": (
        "search",
        2,
        "Can a short motif be detected anywhere in a stream?",
        "Decide whether the adjacent symbols 8 then 9 occur together. Both markers are always present. "
        "Control for marginal token frequency by changing only their spacing.",
        "Independent streams and motif positions.",
    ),
    "register": (
        "transfer",
        8,
        "Which update should a stateful reader retain?",
        "Each write marker stores the following token in a single register. Predict the last stored value "
        "after a variable number of irrelevant tokens. Ignore earlier writes.",
        "More writes compete for the same register.",
    ),
    "binding": (
        "transfer",
        8,
        "Can a decoder look up a value by its key?",
        "A stream contains distinct keys, each followed by one random value. The last token repeats a key. "
        "Predict its associated value with no external lookup table.",
        "More distinct key-value pairs precede the query.",
    ),
    "induction": (
        "transfer",
        8,
        "Can a prefix model continue an earlier subsequence?",
        "The final two symbols reproduce a unique adjacent pair from earlier in the stream. Predict the "
        "symbol that followed the pair. Each part alone occurs in two earlier pairs.",
        "The copied pair comes from further back.",
    ),
    "first-last": (
        "transfer",
        2,
        "Does a compact model retain both endpoints?",
        "Determine whether the first and last tokens match. The classes are balanced and interior "
        "tokens are distractors. Neither endpoint alone predicts the label.",
        "Interior tokens repeat the first endpoint more often.",
    ),
    "order": (
        "transfer",
        2,
        "Can a model recover event order without a fixed timestamp?",
        "Two distinct markers each occur exactly once. Predict which came first. Each marker has the same "
        "marginal frequency and the background vocabulary is shared.",
        "The two events are much closer together.",
    ),
    "consensus": (
        "transfer",
        2,
        "Which pooling strategy estimates a weak global consensus?",
        "A sequence contains votes for one of two outcomes plus irrelevant tokens. Predict the majority. "
        "Votes are shuffled and the orientation of the winning side is random.",
        "The winning side has a narrower margin.",
    ),
    "routing": (
        "transfer",
        4,
        "Can a small decoder switch rules based on an instruction?",
        "An instruction in the first slot chooses which of three registers at the end of the prompt to "
        "read. Other tokens are distractors. Compare a shared head and input-conditioned experts.",
        "The least common instruction during training becomes the most common.",
    ),
    "frequency": (
        "transfer",
        4,
        "Can a tiny model identify the most frequent symbol?",
        "Find the modal symbol among four tokens. Train on shuffled count profiles with one unique "
        "winner. Check whether predictions are robust to a change in ordering.",
        "Symbols cluster into runs, with occasional displaced tokens.",
    ),
    "repair": (
        "transfer",
        8,
        "Can a decoder restore a missing token in a repeated phrase?",
        "Two copies of the same short random phrase appear in a longer stream. One token in the second "
        "copy is masked. Recover its identity using the intact copy.",
        "A longer gap separates the two copies.",
    ),
    "switch": (
        "transfer",
        2,
        "Can a hidden state count transitions instead of token totals?",
        "Classify a binary stream by whether it changes state frequently or rarely. Runs are generated "
        "from equally likely starting states. The label is the generating regime.",
        "The two transition rates become more similar.",
    ),
    "relative": (
        "transfer",
        8,
        "Can a decoder follow a relative pointer?",
        "The last token points to one of the preceding four positions. Return the referenced value. "
        "Use the same vocabulary and context budget for every offset.",
        "The offset distribution shifts toward longer distances.",
    ),
}
TASKS = []


def _task(slug, suite, title, problem, source, shift, metric):
    small = slug in {"indent", "lag", "call", "frequency", "switch"}
    choices = {
        "mixer": ("gru", "conv", "attention", "ffn"),
        "width": ("32" if small else "24", "16", "12"),
        "readout": ("last", "mean", "gated"),
    }
    if slug in {"routing", "consensus", "token-kind"}:
        choices["experts"] = ("shared", "mixture")
    if slug in {
        "lag",
        "first-last",
        "relative",
        "binding",
        "repair",
        "induction",
        "order",
    }:
        choices["position"] = ("learned", "none")
    if slug in {"marked", "motif", "register", "order", "consensus"}:
        metric = "nll"
        choices["mixer"] = ("conv", "gru", "attention")
        choices["readout"] = ("mean", "gated", "last")
    if slug in {"induction", "binding"}:
        choices["mixer"] = ("gru", "attention", "shifted-key")
    if slug == "first-last":
        choices["readout"] = ("last", "mean", "gated", "product")
    return Task(
        slug,
        suite,
        "slm",
        title,
        problem,
        source,
        shift,
        metric,
        choices,
        track="perf" if small else "quality",
        steps=96,
        lr=0.006,
    )


for _slug, (_suite, _n, _title, _problem) in CODE.items():
    TASKS.append(
        _task(
            _slug,
            _suite,
            _title,
            _problem,
            "Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.",
            "Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.",
            "accuracy" if _n <= 3 else "nll",
        )
    )
for _slug, (_suite, _n, _title, _problem, _shift) in MEMORY.items():
    TASKS.append(
        _task(
            _slug,
            _suite,
            _title,
            _problem,
            "Simulated 16-token contexts with a known prediction rule.",
            _shift,
            "accuracy",
        )
    )


def _context(text):
    return list(text.encode("utf-8")[-24:].rjust(24, b"\x00"))


def _tokens(text):
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.NAME:
            yield token, int(keyword.iskeyword(token.string))
        elif token.type in (tokenize.STRING, tokenize.NUMBER):
            yield token, 2
        elif token.type == tokenize.OP:
            yield (
                token,
                3 if token.string in "([{" else 4 if token.string in ")]}" else 5,
            )


def _examples(text, slug):
    if slug == "indent":
        lines = [s for s in text.splitlines() if s.strip()]
        for left, right in zip(lines, lines[1:]):
            diff = len(right) - len(right.lstrip()) - len(left) + len(left.lstrip())
            yield _context(left), int(np.sign(diff)) + 1
        return
    tokens = list(_tokens(text))
    lines = text.splitlines()
    kinds = [k for _, k in tokens]
    for i, (t, k) in enumerate(tokens):
        if slug == "token-kind" and i >= 24:
            yield kinds[i - 24 : i], k
        if slug == "suffix" and k == 0:
            for j, char in enumerate(t.string[3:], 3):
                if "a" <= char <= "z":
                    yield _context(t.string[:j]), ord(char) - 97
        if slug == "call" and k == 0 and i + 1 < len(tokens):
            yield (
                _context(lines[t.end[0] - 1][: t.end[1]]),
                int(tokens[i + 1][0].string == "("),
            )
        if slug == "delimiter" and k == 4:
            yield _context(lines[t.start[0] - 1][: t.start[1]]), ")]}".index(t.string)


@cache
def _corpus(slug, split):
    files = [Path(sklearn.__file__).parent / (f + ".py") for f in FILES[split]]
    if slug == "byte":
        windows = [
            np.lib.stride_tricks.sliding_window_view(
                np.frombuffer(p.read_bytes(), "u1"), 25
            )
            for p in files
        ]
        return np.minimum(np.concatenate(windows), 128)
    return np.array(
        [
            x + [y]
            for p in files
            for x, y in _examples(p.read_text(encoding="utf-8"), slug)
        ],
        dtype=np.uint8,
    )


def _language(slug, split, rng, n):
    rows = _corpus(slug, split)
    if slug in {"delimiter", "call", "indent"}:
        pools = [np.flatnonzero(rows[:, -1] == k) for k in range(CODE[slug][1])]
        size = min(n // len(pools), min(map(len, pools)))
        indices = np.concatenate([rng.choice(p, size, replace=False) for p in pools])
        rng.shuffle(indices)
    else:
        indices = rng.choice(len(rows), min(len(rows), n), replace=False)
    drawn = rows[indices].astype("int64")
    return drawn[:, :-1], drawn[:, -1]


def _memory(slug, rng, n, shifted):
    x = rng.integers(8, size=(n, 16))
    rows = np.arange(n)
    y = rng.integers(2, size=n)
    if slug == "lag":
        y = x[:, -7]
    elif slug == "marked":
        p = rng.integers(14, size=n)
        x[rows, p] = 8
        y = x[rows, p + 1]
    elif slug in ("motif", "order"):
        p = rng.integers(8 if not shifted else 13, size=n)
        q = p + (rng.integers(1, 4, size=n) if shifted else rng.integers(3, 9, size=n))
        if slug == "motif":
            # Identical position marginals for each marker in the two classes.
            p = rng.integers(15, size=n)
            x[rows, p] = 8
            x[rows, np.where(y == 1, p + 1, (p + 7) % 15 + 1)] = 9
        else:
            x[rows, p], x[rows, q] = 8 + y, 9 - y
    elif slug in ("register", "binding"):
        count = 5 if shifted else 3
        p = np.sort(rng.random((n, 7)).argsort(axis=1)[:, :count], axis=1) * 2
        keys = rng.random((n, 8)).argsort(axis=1)[:, :count] + 8
        x[rows[:, None], p] = 8 if slug == "register" else keys
        j = np.full(n, count - 1)
        if slug == "binding":
            j = rng.integers(count, size=n)
            x[:, -1] = keys[rows, j]
        y = x[rows, p[rows, j] + 1]
    elif slug == "induction":
        # Four combinations of two binary keys, permuted independently per row.
        pairs = rng.random((n, 4)).argsort(axis=1)
        x[:, 0:12:3] = 8 + pairs // 2
        x[:, 1:12:3] = 10 + pairs % 2
        x[:, 2:12:3] = rng.random((n, 8)).argsort(axis=1)[:, :4]
        p = (
            3 * rng.integers(0, 2, size=n)
            if shifted
            else 3 * rng.integers(1, 4, size=n)
        )
        x[:, -2:] = x[rows[:, None], p[:, None] + np.arange(2)]
        y = x[rows, p + 2]
    elif slug == "first-last":
        x[:, -1] = (x[:, 0] + (1 - y) * rng.integers(1, 8, size=n)) % 8
        if shifted:
            x[:, 1:15:3] = x[:, 0:1]
    elif slug == "consensus":
        k = 7 if shifted else 9
        x[:, :k], x[:, k:12], x[:, 12:] = y[:, None], 1 - y[:, None], 2
        x = rng.permuted(x, axis=1)
    elif slug in ("routing", "relative"):
        count = 3 if slug == "routing" else 4
        weights = np.arange(1, count + 1) if shifted else np.arange(count, 0, -1)
        p = rng.choice(count, size=n, p=weights / weights.sum())
        if slug == "routing":
            x[:, 0], x[:, -3:] = 8 + p, rng.integers(4, size=(n, 3))
            y = x[rows, -3 + p]
        else:
            x[:, -1] = 8 + p
            y = x[rows, -2 - p]
    elif slug == "frequency":
        y = rng.integers(4, size=n)
        profiles = np.array([[7, 3, 3, 3], [6, 4, 3, 3], [6, 5, 3, 2], [8, 4, 2, 2]])
        for i, counts in enumerate(profiles[rng.integers(len(profiles), size=n)]):
            x[i] = np.repeat((y[i] + np.arange(4)) % 4, counts)
        if shifted:
            # Random block order and two random swaps per stream.
            rank = rng.random((n, 4))
            x = np.take_along_axis(x, rank[rows[:, None], x].argsort(axis=1), axis=1)
            for _ in range(2):
                a, b = rng.integers(16, size=(2, n))
                x[rows, a], x[rows, b] = x[rows, b], x[rows, a]
        else:
            x = rng.permuted(x, axis=1)
    elif slug == "repair":
        start = 0 if shifted else 4
        x[:, 11:] = x[:, start : start + 5]
        p = rng.integers(5, size=n) + 11
        y = x[rows, p]
        x[rows, p] = 8
    elif slug == "switch":
        prob = 0.3 if shifted else 0.15
        changes = rng.random((n, 15)) < np.where(y[:, None], 1 - prob, prob)
        x = np.cumsum(np.column_stack([rng.integers(2, size=n), changes]), axis=1) % 2
    else:
        raise ValueError(slug)
    return x, y


def data(task, split, seed):
    rng = np.random.default_rng(seed)
    if task.slug in CODE:
        x, y = _language(task.slug, split, rng, 8192 if split == "train" else 2048)
    else:
        x, y = _memory(
            task.slug,
            rng,
            4096 if split == "train" else 768,
            split == "test" and task.suite == "transfer",
        )
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class PrefixModel(nn.Module):
    """Read a complete prefix, producing one logit per possible next symbol."""

    def __init__(self, task, config):
        super().__init__()
        d = int(config["width"])
        source = CODE if task.slug in CODE else MEMORY
        classes = source[task.slug][1]
        self.token = nn.Embedding(256 if task.slug in CODE else 16, d)
        self.position = (
            nn.Embedding(24 if task.slug in CODE else 16, d)
            if config.get("position", "learned") == "learned"
            else None
        )
        self.pair_keys = task.slug == "induction"
        self.kind = config["mixer"]
        if self.kind == "gru":
            self.mix = nn.GRU(d, d, batch_first=True)
        elif self.kind == "conv":
            self.mix = nn.Sequential(
                nn.Conv1d(d, d, 3, padding=1),
                nn.GELU(),
                nn.Conv1d(d, d, 3, padding=2, dilation=2),
            )
        elif self.kind == "shifted-key":
            self.mix = nn.Linear(d, d)
        elif self.kind == "attention":
            self.mix = nn.MultiheadAttention(d, 2, batch_first=True)
        else:
            self.mix = nn.Sequential(
                nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
            )
        self.pool = config["readout"]
        if self.pool == "gated":
            self.gate = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)
        experts = 3 if config.get("experts") == "mixture" else 1
        self.heads = nn.ModuleList(nn.Linear(d, classes) for _ in range(experts))
        if experts > 1:
            self.router = nn.Linear(d, experts)

    def forward(self, x):
        z = self.token(x)
        if self.position is not None:
            z = z + 0.35 * self.position(torch.arange(x.size(1)))
        if self.kind == "gru":
            h = self.mix(z)[0]
        elif self.kind == "shifted-key":
            # At each observed position retrieve successors of matching earlier keys.
            keys = torch.cat((z.roll(1, 1), z), dim=-1) if self.pair_keys else z
            weights = (keys @ keys[:, :-1].transpose(-1, -2)) / z.size(-1) ** 0.5
            h = self.mix(weights.softmax(-1) @ z[:, 1:])
        elif self.kind == "attention":
            h = self.mix(z, z, z, need_weights=False)[0] + z
        elif self.kind == "conv":
            h = self.mix(z.transpose(1, 2)).transpose(1, 2)
        else:
            h = self.mix(z)
        if self.pool == "product":
            rep = h[:, 0] * h[:, -1]
        elif self.pool == "last":
            rep = h[:, -1]
        elif self.pool == "mean":
            rep = h.mean(1)
        else:
            rep = (self.gate(h).softmax(1) * h).sum(1)
        rep = self.norm(rep)
        if len(self.heads) == 1:
            return self.heads[0](rep)
        logits = torch.stack([head(rep) for head in self.heads], 1)
        return (self.router(rep).softmax(-1).unsqueeze(-1) * logits).sum(1)


def build(task, config):
    return PrefixModel(task, config)
