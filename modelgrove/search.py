"""BM25, PriorMap v3 hybrid retrieval and a separate semantic L1 intervention."""
import gzip
import json
import math
import re
from collections import Counter
from functools import lru_cache
from statistics import mean

from .graph import ASSETS, digest, indexes

STOP = set(("a an the is was are were and or to can be with do does have for this that which how "
            "it by on at of as what when will for i should do we my in if would has one there why "
            "some from our given two into than still about could you even between then also").split())
MODES = ("lexical", "hybrid", "routed")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def terms(text):
    return [t for t in re.findall(r"[a-z]+|[0-9]+(?:\.[0-9]+)?", text.lower()) if t not in STOP]


def order(scores):
    return sorted(scores, key=lambda key: (-scores[key], key))


def normalize(scores):
    peak = max(scores.values()) or 1
    return {key: val / peak for key, val in scores.items()}


class BM25:
    def __init__(self, docs):
        self.bags = {key: Counter(terms(text)) for key, text in docs.items()}
        self.df = Counter(t for bag in self.bags.values() for t in bag)
        self.avg = mean(sum(bag.values()) for bag in self.bags.values()) or 1

    def score(self, query):
        tokens, n = sorted(set(terms(query))), len(self.bags)
        scores = {}
        for key, bag in self.bags.items():
            k = 1.2 * (0.25 + 0.75 * sum(bag.values()) / self.avg)
            scores[key] = sum(
                math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                * 2.2 * bag[t] / (bag[t] + k)
                for t in tokens if bag[t]
            )
        return normalize(scores)


def l1_text(node):
    return node["question"] + " " + " ".join(b["condition"] for b in node.get("branches", []))


def key_for(text):
    return digest(text.encode())


@lru_cache(maxsize=1)
def fixture_vectors():
    cache = {}
    for filename in ("minilm.json.gz", "patio-vectors.json.gz"):
        with gzip.open(ASSETS / filename, "rt", encoding="utf-8") as fp:
            cache.update(json.load(fp))
    return cache


class Vectors:
    """The bundled cache is read only. New inputs stay in memory."""
    def __init__(self, encoder=None):
        self.encoder = encoder
        self.extra = {}
        self.net = None

    def get(self, texts):
        keys = list(dict.fromkeys(texts))
        cache = fixture_vectors()
        missing = [t for t in keys if key_for(t) not in cache and t not in self.extra]
        if missing:
            if not self.encoder:
                raise ValueError("Uncached text. Use --mode lexical or enable --encoder online.")
            self.extra.update(self.encode(missing))
        return {t: self.extra[t] if t in self.extra else cache[key_for(t)] for t in keys}

    def encode(self, texts):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ValueError("Install the optional dependencies with pip install '.[semantic]'") from exc
        if self.net is None:
            options = {"revision": REVISION} if self.encoder == "online" else {"local_files_only": True}
            loc = MODEL if self.encoder == "online" else self.encoder
            self.tok = AutoTokenizer.from_pretrained(loc, **options)
            self.net = AutoModel.from_pretrained(loc, use_safetensors=True, **options).eval()
        out = {}
        with torch.inference_mode():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                inputs = self.tok(chunk, return_tensors="pt", truncation=True, max_length=256, padding=True)
                v = self.net(**inputs).last_hidden_state
                if v.shape[-1] != 384:
                    raise ValueError("Expected the 384-dimensional MiniLM encoder")
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (v * mask).sum(1) / mask.sum(1)
                for text, row in zip(chunk, torch.nn.functional.normalize(pooled, dim=-1).tolist()):
                    out[text] = [round(x, 8) for x in row]
        return out


def cosine(a, b):
    return max(0.0, sum(x * y for x, y in zip(a, b, strict=True)))


class Index:
    def __init__(self, g, vectors=None):
        self.graph = g
        self.parents, self.refs = indexes(g)
        self.vectors = vectors or Vectors()
        self.topics = {k: l1_text(v) for k, v in g["l1"].items()}
        playbooks = {k: " ".join(v[t] for t in ("question", "answer", "action", "check"))
                     for k, v in g["l2"].items()}
        cards = {k: " ".join(v[t] for t in ("title", "claim", "limit"))
                 for k, v in g["evidence"].items()}
        self.docs = {k: text + " " + " ".join(g["evidence"][i]["title"] for i in sorted(self.refs[k]))
                     for k, text in playbooks.items()}
        self.bm25 = [BM25(d) for d in (self.topics, playbooks, cards)]

    def score(self, query, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown ranking mode {mode}")
        a, b, c = [index.score(query) for index in self.bm25]
        route = {k for k in order(a)[:2] if a[k] > 0}
        lex = {k: 0.65 * b[k] + 0.25 * max((a[t] for t in self.parents[k] & route), default=0)
               + 0.10 * max(c[t] for t in self.refs[k]) for k in b}
        if mode == "lexical":
            return lex
        texts = [query, *self.docs.values()]
        if mode == "routed":
            texts.extend(self.topics.values())
        vec = self.vectors.get(texts)
        dense = normalize({k: cosine(vec[query], vec[t]) for k, t in self.docs.items()})
        lexical = normalize(lex)
        hybrid = {k: 0.4 * lexical[k] + 0.6 * dense[k] for k in b}
        if mode == "hybrid":
            return hybrid
        # An extra parent can help its children, but never excludes competing routes.
        parent = {k: cosine(vec[query], vec[t]) for k, t in self.topics.items()}
        return {k: 0.8 * hybrid[k] + 0.2 * max(parent[t] for t in self.parents[k]) for k in b}

    def rank(self, query, mode="lexical", k=3):
        scores = self.score(query, mode)
        return [(key, scores[key]) for key in order(scores) if scores[key] > 0][:k]

    def ask(self, query, mode="lexical", k=3):
        return [dict(playbook=self.graph["l2"][key], score=round(score, 6),
                     parents=[self.graph["l1"][p]["question"] for p in sorted(self.parents[key])],
                     evidence=[self.graph["evidence"][i] for i in sorted(self.refs[key])])
                for key, score in self.rank(query, mode, k)]
