"""Small catalog decoders and slate rankers.

The GR targets are two-token codes with 8 groups and 8 slots. All 64 outputs
participate in training and evaluation. Simulations generate independent
requests, with a shared catalog and a fresh draw of observations per split.
The support ranker instead uses a fixed split of real repository queries.
"""

import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .spec import Task


def _gr(slug, suite, title, problem, source, shift, reductions, perf=False):
    return Task(
        slug, suite, "gr", title,
        problem + " Predict one group token and one conditional slot from twelve events. "
        "Keep the 64-item catalog and use full-catalog scoring.",
        "Simulated sessions. " + source, shift, "ndcg@10",
        {"history": ("mean", *reductions), "slot": ("local", "shared"),
         "width": ("24", "12")},
        track="perf" if perf else "quality",
    )


TASKS = [
    _gr(
        "session-turn", "public", "How quickly should a music decoder adapt to a new listening session?",
        "A listener changes playlists mid-session. Some songs are exploratory plays. "
        "Decide how much earlier listening to retain when predicting the next genre and artist.",
        "Two consecutive noisy preference regimes per user, with a late switch.",
        "Fresh listeners with the same switch pattern.", ("last-three", "attention"),
    ),
    _gr(
        "lessons", "public", "How should a course recommender learn which lesson comes next?",
        "Learners move through numbered lessons in one subject. They also review previous material. "
        "Compare sequence summaries for predicting the next subject and lesson number.",
        "A progression through an eight-lesson cycle interrupted by review events.",
        "New students following the same curriculum.", ("last", "recurrent"),
    ),
    _gr(
        "basket-compression", "public", "How small can a decoder for repeat grocery orders be?",
        "A grocery customer orders different products but tends to favor a department and pack size. "
        "Choose a compact history representation and decide whether to share size predictors across departments.",
        "Department and pack preferences with occasional independent substitutions.",
        "Independent orders from the same preference distribution.", ("last", "attention"), True,
    ),
    _gr(
        "weekly", "transfer", "Which past orders predict demand on a particular weekday?",
        "Each household follows a weekly routine. A request includes its weekday and the weekday "
        "of every past order. Compare ways of aggregating purchases across days.",
        "Household-specific weekday preferences with substitutions and skipped shopping days.",
        "Changed shopping frequency alters the spacing of comparable orders.", ("calendar", "last-three"),
    ),
    _gr(
        "intent-strength", "transfer", "Can a feed separate deliberate saves from casual views?",
        "A user browses widely but saves a smaller set of posts. Each event includes its action type. "
        "Choose how that information should enter the prediction of the next saved post.",
        "Saves and views from a mixture of lasting preferences and unrelated browsing.",
        "An increase in casual browsing changes the mix of events.", ("action", "attention"),
    ),
    _gr(
        "query-history", "transfer", "How should a product decoder use a shopper’s category query?",
        "A search specifies a category. The shopper tends to buy a different brand within each category. "
        "Use the request and their past purchases to predict the next category and brand.",
        "One preferred brand per user and category with intermittent alternative purchases.",
        "More categories compete for space in the history.", ("query", "attention"),
    ),
    _gr(
        "tail-sizes", "transfer", "How should a fashion decoder generalize to uncommon size combinations?",
        "A customer’s history signals both garment type and size. Many garment types have only a few "
        "common sizes in the training catalog. Compare how much information to share across item codes.",
        "Correlated garment and size choices observed through noisy purchase histories.",
        "Previously rare garment and size combinations make up more orders.", ("last-three", "recurrent"),
    ),
    _gr(
        "uneven-time", "transfer", "Can a compact decoder handle long gaps between store visits?",
        "The last twelve visits may span days or months. The current shopping need is temporary. "
        "Each event includes its age in days. Choose a small decoder that retains ranking quality.",
        "Independent inter-visit gaps and a short-lived shopping need superimposed on older activity.",
        "The distribution of time between visits changes.", ("elapsed", "last-three"), True,
    ),
    _gr(
        "cross-store", "transfer", "How can one decoder use two stores with different item codes?",
        "Two storefronts sell related products under separate numbering conventions. "
        "A store tag is available for every interaction. Recommend for the first storefront.",
        "The other store reverses the within-category item numbering. Customers use both stores.",
        "The secondary store contributes a larger share of the history.", ("store", "attention"),
    ),
    _gr(
        "replay", "transfer", "Which recent podcast is a listener likely to replay?",
        "Listeners often revisit a particular episode among otherwise varied plays. "
        "Past episodes remain eligible for recommendation. Choose how to summarize repeated listens.",
        "One favorite episode recurs at random positions among exploratory plays.",
        "Shorter repeat runs make favorite episodes harder to identify.", ("frequency", "last"),
    ),
]


def _sessions(slug, rng, n, shift):
    # Labels are sampled preferences, never computed from future features.
    shape = (n, 12)
    row = np.arange(n)[:, None]
    pos = np.arange(12)[None, :]
    group, slot = rng.integers(8, size=(2, n, 1))
    context = np.zeros((n, 1), dtype=int)
    tag = np.zeros(shape, dtype=int)
    age = np.zeros(shape)
    keep_g = keep_s = .85
    g, s = group, slot
    if slug == "session-turn":
        recent = pos >= rng.integers(8, 11, size=(n, 1))
        g = np.where(recent, group, rng.integers(8, size=(n, 1)))
        s = np.where(recent, slot, rng.integers(8, size=(n, 1)))
    elif slug == "lessons":
        # Final completed lesson is reliable. Earlier visits can be reviews.
        review = rng.binomial(1, .25, shape) * rng.integers(1, 4, shape)
        review[:, -1] = 0
        s = (slot + pos - 12 - review) % 8
        keep_s = 1.
    elif slug == "basket-compression":
        keep_g, keep_s = .55, .48
    elif slug == "weekly":
        context = rng.integers(7, size=(n, 1))
        gaps = rng.integers(1, 5 if shift else 3, shape)
        tag = (context - np.cumsum(gaps[:, ::-1], axis=1)[:, ::-1]) % 7
        departments, products = rng.integers(8, size=(2, n, 7))
        group, slot = departments[row, context], products[row, context]
        g, s = departments[row, tag], products[row, tag]
    elif slug == "intent-strength":
        tag = rng.binomial(1, .2 if shift else .4, shape)
        keep_g = keep_s = np.where(tag, .9, .12)
    elif slug == "query-history":
        context = group
        brands = rng.integers(8, size=(n, 8))
        g = (group + rng.integers(6 if shift else 3, size=shape)) % 8
        slot, s = brands[row, context], brands[row, g]
        keep_g = 1.
    elif slug == "tail-sizes":
        slot = np.where(rng.random((n, 1)) < (.25 if shift else .85),
                        (group + rng.integers(2, size=(n, 1))) % 8, slot)
        s = slot
        keep_g, keep_s = .72, .52
    elif slug == "uneven-time":
        gaps = rng.exponential(3.0 if shift else 1.6, shape)
        age = np.cumsum(gaps[:, ::-1], axis=1)[:, ::-1]
        keep_g = keep_s = .93 * np.exp(-age / 6)
    elif slug == "cross-store":
        tag = rng.binomial(1, .78 if shift else .45, shape)
        s = np.where(tag, 7 - slot, slot)
        keep_s = .7
    elif slug == "replay":
        favorite = rng.random(shape) < (.28 if shift else .45)
        keep_g = keep_s = favorite.astype(float)
    else:
        raise ValueError(slug)
    g = np.where(rng.random(shape) < keep_g, g, rng.integers(8, size=shape))
    s = np.where(rng.random(shape) < keep_s, s, rng.integers(8, size=shape))
    x = np.stack([g, s, tag, np.broadcast_to(context, shape), age], axis=-1)
    # Occasional exploration even when the user's preference is well identified.
    y = np.where(rng.random(n) < .08, rng.integers(64, size=n), (8 * group + slot).ravel())
    return x, y


class Catalog(nn.Module):
    """Joint log p(group, slot) with local or shared second-token logits."""

    def __init__(self, task, config):
        super().__init__()
        w = int(config["width"])
        self.mode = config["history"]
        self.group = nn.Embedding(8, w)
        self.slot = nn.Embedding(8, w)
        self.tag = nn.Embedding(8, w) if task.slug in {"weekly", "intent-strength", "cross-store"} else None
        self.context = nn.Embedding(8, w) if task.slug in {"weekly", "query-history"} else None
        self.age = nn.Linear(1, w, bias=False) if task.slug == "uneven-time" else None
        if self.mode == "attention":
            self.score = nn.Sequential(nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 1))
        elif self.mode == "recurrent":
            self.sequence = nn.GRU(w, w, batch_first=True)
        elif self.mode == "store":
            self.secondary = nn.Embedding(8, w)
        self.coarse = nn.Linear(w, 8)
        self.local = config["slot"] == "local"
        if self.local:
            self.fine = nn.Linear(w, 64)
        else:
            # Shared slot scores with a conditional prior on the coarse token.
            self.fine = nn.Linear(w, 8)
            self.prior = nn.Parameter(torch.zeros(8, 8))

    def forward(self, x):
        group, slot, tag, context = x[:, :, :4].long().unbind(-1)
        age = x[:, :, 4]
        item = self.slot(slot)
        if self.mode == "store":
            item = torch.where(tag.bool().unsqueeze(-1), self.secondary(slot), item)
        events = self.group(group) + item
        if self.tag is not None:
            events = events + self.tag(tag)
        if self.age is not None:
            events = events + self.age(torch.log1p(age).unsqueeze(-1))
        if self.mode == "last":
            h = events[:, -1]
        elif self.mode == "last-three":
            h = events[:, -3:].mean(1)
        elif self.mode == "recurrent":
            h = self.sequence(events)[1][0]
        elif self.mode == "attention":
            h = (events * self.score(events).softmax(1)).sum(1)
        else:
            weights = torch.ones_like(age)
            if self.mode == "frequency":
                ids = group * 8 + slot
                weights = (ids[:, :, None] == ids[:, None, :]).sum(2).float()
            elif self.mode == "elapsed":
                weights = torch.exp(-age / 4)
            elif self.mode == "calendar":
                weights = weights + 12 * (tag == context)
            elif self.mode == "query":
                weights = weights + 12 * (group == context)
            elif self.mode == "action":
                weights = weights + 8 * tag
            h = (events * weights.unsqueeze(2)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-8)
        if self.context is not None:
            h = h + self.context(context[:, 0])
        coarse = self.coarse(h).log_softmax(-1)
        fine = self.fine(h)
        conditional = fine.view(-1, 8, 8) if self.local else fine[:, None, :] + self.prior
        return (coarse[:, :, None] + conditional.log_softmax(-1)).flatten(1)


def _slate(slug, suite, title, problem, source, shift, features, perf=False):
    return Task(
        slug, suite, "dnn", title,
        problem + " Score the same sixteen candidates with a shared neural network.",
        "Simulated choice data. " + source, shift, "ndcg@10",
        {"features": ("raw", *features), "width": ("32", "16", "8")},
        track="perf" if perf else "quality",
    )


TASKS += [
    Task(
        "ad-fields", "public", "dnn", "How should a conversion model combine dense fields at different scales?",
        "A single ad model predicts conversion after a click. Five numeric fields span several "
        "orders of magnitude alongside two continuous engagement features and a one-hot campaign. "
        "Compare input transforms without using batch statistics at serving time.",
        "Simulated clicks with heavy-tailed fields, campaign effects and Bernoulli conversion labels.",
        "New clicks from the same campaign mix.", "nll",
        {"features": ("raw", "log", "bounded"), "width": ("32", "16", "8")},
    ),
    _slate(
        "bundle", "public", "Which interactions help a store recommend compatible accessories?",
        "A shopper has selected a device. Both devices and accessories have six compatibility "
        "coordinates. Choose how to represent the relationship between each pair.",
        "Device and accessory features with choice probabilities driven by compatibility.",
        "New device and accessory combinations.", ("products", "gaps"),
    ),
    Task(
        "support-search", "public", "dnn", "How compact can a code search reranker be on an unseen repository?",
        "A new technical question has fourteen candidate playbooks and one relevant result. "
        "Each candidate has three lexical overlap scores and two frozen embedding similarities. "
        "Choose a small network that assigns probabilities over the entire candidate list.",
        "Instinct modelgrove/assets. 71 single-target questions from five repositories, including "
        "issue titles and authored probes. Train on ColBERT, OpenOneRec and PyGaggle, validate on RQ-VAE.",
        "Fourteen SPLADE questions. Small sample, no repository overlap with training.", "nll",
        {"features": ("raw", "relative", "standardized"), "width": ("32", "12", "4")}, track="perf",
    ),
    _slate(
        "price-band", "transfer", "How should a ranker represent an offer relative to a shopper’s budget?",
        "Travelers choose among hotel offers. Each option has a price and a quality estimate. "
        "The shopper’s usual nightly spend accompanies every offer. Price sensitivity can differ above and below that amount.",
        "Noisy utility with asymmetric price mismatch penalties and continuous quality scores.",
        "A market with higher prices and budgets.", ("price-gap", "over-budget"),
    ),
    _slate(
        "creative", "transfer", "Can a feed ranker handle unreliable image or caption embeddings?",
        "A viewer profile, image and caption each supply four coordinates. An ingestion flag "
        "marks which source passed review. Choose a way to combine the two modalities.",
        "One informative modality and one noisy modality per candidate with an observed reliability flag.",
        "The distribution of reliable modalities changes.", ("two-scores", "routed"),
    ),
    _slate(
        "slate-scale", "transfer", "How can a small ranker compare scores from different markets?",
        "Two upstream recommenders score each product. Their offsets and scales vary with the "
        "request, and their outputs have different predictive strength. Choose a compact slate scorer.",
        "Two noisy recommendation channels with market-dependent affine calibration.",
        "Larger between-market differences in the scale of each signal.", ("relative", "standardized"), True,
    ),
    _slate(
        "novelty", "transfer", "How should a news ranker handle near-duplicate stories?",
        "Each story has a three-dimensional topic vector and a personal relevance estimate. "
        "The slate may include several stories covering one event. Readers value distinct coverage.",
        "A mixture of independent stories and noisy versions of one event with diminishing novelty.",
        "More stories originate from the same event.", ("centroid", "neighbors"),
    ),
    _slate(
        "promotion", "transfer", "How can a product ranker generalize beyond a promotional campaign?",
        "Two relevance measurements and a promotion score are available for each product. "
        "Campaign targeting favored products the customer already liked during training. "
        "Decide how much access to give the network to this signal.",
        "Two noisy readings of purchase intent plus a placement signal correlated with intent at training time.",
        "A new promotion policy changes which products receive prominent placement.", ("organic", "drop-promo"),
    ),
    _slate(
        "complements", "transfer", "How should a model link a basket to complementary products?",
        "A shopper’s basket and potential additions have separate four-coordinate descriptions. "
        "An attribute of the basket can make a different attribute of an addition valuable. "
        "Choose how the ranker should combine both sets of attributes.",
        "Complementary demand via a fixed interaction matrix between basket and product fields.",
        "Baskets shift toward a different distribution of attributes.", ("products", "outer"),
    ),
    _slate(
        "feedback", "transfer", "How compactly can a recommender use both likes and dislikes?",
        "A profile stores separate four-dimensional averages for likes and dislikes. Each new "
        "video is in the same space. Compare ways of combining the two sources of feedback.",
        "Choices favor agreement with likes and penalize similarity to dislikes.",
        "The two feedback profiles overlap more often.", ("two-scores", "contrast"), True,
    ),
]


def _support(split):
    """Disjoint repositories. Only singly relevant questions enter the softmax."""
    repos = {"train": ("colbert", "onerec", "pygaggle"), "val": ("rqvae",), "test": ("splade",)}
    root = Path(__file__).resolve().parents[2] / "modelgrove" / "assets"
    with gzip.open(root / "minilm.json.gz", "rt", encoding="utf8") as f:
        vectors = json.load(f)
    with gzip.open(root / "source-index.json.gz", "rt", encoding="utf8") as f:
        index = json.load(f)

    def words(text):
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def vector(text):
        return np.array(vectors[hashlib.sha256(text.encode()).hexdigest()])

    features, labels = [], []
    for repo in repos[split]:
        path = root / f"{repo}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != index[repo]["graph_digest"]:
            raise ValueError(f"Stale code features for {repo}")
        graph = json.loads(path.read_text(encoding="utf8"))
        ids = sorted(graph["l2"])
        docs = []
        for key in ids:
            book = graph["l2"][key]
            fields = [book[k] for k in ("question", "answer", "action", "check")]
            cites = sorted(e["target"] for e in graph["edges"]
                           if e["source"] == key and e["relation"] == "supported_by")
            text = " ".join(fields + [graph["evidence"][k]["title"] for k in cites])
            code = index[repo]["rows"][key]
            docs.append((words(fields[0]), words(text), words(code["bag"]), vector(text), code["vec"]))
        for row in json.loads((root / f"{repo}-queries.json").read_text(encoding="utf8")):
            if len(row["required"]) != 1:
                continue
            terms, q = words(row["query"]), vector(row["query"])
            slate = []
            for title, book, code, book_vec, code_vec in docs:
                overlap = [len(terms & d) / len(terms | d) for d in (title, book, code)]
                slate.append([*overlap, q @ book_vec, q @ code_vec])
            features.append(slate)
            labels.append(ids.index(row["required"][0]))
    return np.array(features), np.array(labels)


def _clicks(rng, n):
    fields = rng.normal(size=(n, 5))
    numeric = np.expm1(np.abs(fields) * [1., 2., 3., 1.5, 2.5]) * np.sign(fields)
    engagement = rng.normal(size=(n, 2))
    campaign = rng.integers(4, size=n)
    score = fields @ [1., -.8, 0., .5, 0.] + engagement[:, 0] * fields[:, 3]
    score += np.array([-.8, .5, -.2, .3])[campaign] - 1.5
    x = np.column_stack([numeric, engagement, np.eye(4)[campaign]])
    y = rng.binomial(1, torch.sigmoid(torch.from_numpy(score)).numpy())
    return x, y


def _offers(slug, rng, n, shift):
    """Sample a winner via random utility. Candidate ordering carries no signal."""
    shape = (n, 16)
    normal = rng.standard_normal

    def profile(d):
        return np.broadcast_to(normal((n, 1, d)), (*shape, d))

    if slug == "bundle":
        device, accessory = profile(6), normal((*shape, 6))
        x = np.concatenate([device, accessory], axis=-1)
        utility = -np.linalg.norm(device - accessory, axis=-1) * 3
    elif slug == "price-band":
        budget = rng.uniform(1., 3., (n, 1)) + (2. if shift else 0.)
        price = budget + rng.uniform(-1., 1., shape)
        quality = normal(shape)
        x = np.stack([np.broadcast_to(budget, shape), price, quality], axis=-1)
        utility = 1.5 * quality + np.minimum(price - budget, 0) * 4 - np.maximum(price - budget, 0) * 9
    elif slug == "creative":
        user = profile(4)
        image, text = normal((2, *shape, 4))
        flag = rng.binomial(1, .2 if shift else .65, size=(*shape, 1))
        x = np.concatenate([user, image, text, flag], axis=-1)
        utility = (user * np.where(flag, image, text)).sum(-1)
    elif slug == "slate-scale":
        latent = normal((*shape, 2))
        scale = np.exp(normal((n, 1, 2)) * (1.5 if shift else .6))
        x = scale * latent + normal((n, 1, 2))
        utility = latent @ [1.7, 1.1] + .3 * normal(shape)
    elif slug == "novelty":
        event = normal((n, 1, 3))
        repeated = rng.random(shape) < (.65 if shift else .35)
        stories = np.where(repeated[..., None], event + .07 * normal((*shape, 3)), normal((*shape, 3)))
        relevance = normal(shape)
        x = np.concatenate([stories, relevance[..., None]], axis=-1)
        utility = 1.6 * relevance - 3 * repeated
    elif slug == "promotion":
        intent = normal(shape)
        organic = intent[..., None] + .55 * normal((*shape, 2))
        promo = (-.3 if shift else .85) * intent + .35 * normal(shape)
        x = np.concatenate([organic, promo[..., None]], axis=-1)
        utility = 2 * intent
    elif slug == "complements":
        basket = profile(4) + (np.array([.6, -.5, .8, -.6]) if shift else 0.)
        item = normal((*shape, 4))
        x = np.concatenate([basket, item], axis=-1)
        utility = (np.roll(basket, 1, axis=-1) * item).sum(-1)
    elif slug == "feedback":
        likes = profile(4)
        dislikes = (.7 * likes + .7 * profile(4)) if shift else profile(4)
        item = normal((*shape, 4))
        x = np.concatenate([item, likes, dislikes], axis=-1)
        utility = (item * (likes - .7 * dislikes)).sum(-1)
    else:
        raise ValueError(slug)
    return x, np.argmax(utility + rng.gumbel(size=shape), axis=1)


_INPUTS = {
    "ad-fields": 11, "bundle": 12, "support-search": 5, "price-band": 3, "creative": 13,
    "slate-scale": 2, "novelty": 4, "promotion": 3, "complements": 8, "feedback": 12,
}


class Ranker(nn.Module):
    """Pair or slate features, then a shared one-hidden-layer scorer."""

    def __init__(self, task, config):
        super().__init__()
        self.mode = config["features"]
        self.binary = task.slug == "ad-fields"
        w = int(config["width"])
        sample = torch.zeros(1, 16, _INPUTS[task.slug])
        d = self.transform(sample).shape[-1]
        self.net = nn.Sequential(nn.Linear(d, w), nn.SiLU(), nn.Linear(w, 2 if self.binary else 1))

    def transform(self, x):
        mode = self.mode
        if mode == "raw":
            return x
        if mode in {"log", "bounded"}:
            z = x[..., :5]
            value = z.sign() * torch.log1p(z.abs()) if mode == "log" else z / (1 + z.abs())
            return torch.cat([value, x[..., 5:]], -1)
        if mode in {"products", "gaps", "outer"}:
            a, b = x.chunk(2, dim=-1)
            if mode == "outer":
                extra = (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2)
            else:
                extra = a * b if mode == "products" else (a - b).abs()
            return torch.cat([x, extra], -1)
        if mode in {"relative", "standardized"}:
            centered = x - x.mean(1, keepdim=True)
            if mode == "relative":
                return centered
            return centered / x.std(1, keepdim=True, correction=0).clamp_min(1e-6)
        if mode in {"price-gap", "over-budget"}:
            gap = x[..., 1:2] - x[..., :1]
            return torch.cat([x, gap.abs() if mode == "price-gap" else gap.relu()], -1)
        if mode in {"two-scores", "routed", "contrast"}:
            item, a, b = x[..., :12].chunk(3, dim=-1)
            if mode == "routed":
                return item * torch.where(x[..., 12:] > .5, a, b)
            if mode == "contrast":
                return item * (a - b)
            return torch.cat([(item * a).sum(-1, keepdim=True), (item * b).sum(-1, keepdim=True), x[..., 12:]], -1)
        if mode in {"centroid", "neighbors"}:
            z = x[..., :3]
            if mode == "centroid":
                extra = (z - z.mean(1, keepdim=True)).norm(dim=-1, keepdim=True)
            else:
                # Exclude the story itself from the soft density count.
                extra = (torch.exp(-torch.cdist(z, z).square() * 4).sum(-1, keepdim=True) - 1)
            return torch.cat([x, extra], -1)
        if mode == "organic":
            return x[..., :2]
        if mode == "drop-promo":
            promo = nn.functional.dropout(x[..., 2:], p=.7, training=self.training)
            return torch.cat([x[..., :2], promo], -1)
        raise ValueError(mode)

    def forward(self, x):
        logits = self.net(self.transform(x))
        return logits if self.binary else logits.squeeze(-1)


def data(task, split, seed):
    rng = np.random.default_rng(seed)
    n = 1536 if split == "train" else 512
    shift = task.suite == "transfer" and split == "test"
    if task.family == "gr":
        x, y = _sessions(task.slug, rng, n, shift)
    elif task.slug == "support-search":
        x, y = _support(split)
    elif task.slug == "ad-fields":
        x, y = _clicks(rng, n)
    else:
        x, y = _offers(task.slug, rng, n, shift)
    return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)


def build(task, config):
    return Catalog(task, config) if task.family == "gr" else Ranker(task, config)
