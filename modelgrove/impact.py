"""Paired retrieval evaluation with identical source targets and a fixed three-result budget."""
import gzip
import json
from functools import lru_cache
from math import comb
from statistics import mean

from .graph import ADDITIONS, ASSETS, EXAMPLES, ORIGINAL, digest, examples, load, union_graph
from .grow import check_queries
from .search import BM25, Index, cosine, normalize, order


def top(scores):
    return [k for k in order(scores)[:3] if scores[k] > 0]


def blend(lexical, dense):
    return {k: 0.4 * lexical[k] + 0.6 * dense[k] for k in lexical}


@lru_cache(maxsize=1)
def source_cache():
    with gzip.open(ASSETS / "source-index.json.gz", "rt", encoding="utf-8") as fp:
        return json.load(fp)


class MatchedIndex(Index):
    """One source excerpt per audited L2. All controls return the same playbook IDs."""
    def __init__(self, name, vectors=None):
        if name not in ADDITIONS:
            raise ValueError("Matched code search requires one of " + ", ".join(ADDITIONS))
        super().__init__(load(name), vectors)
        cache = source_cache()[name]
        if digest((ASSETS / f"{name}.json").read_bytes()) != cache["graph_digest"]:
            raise ValueError(f"Rebuild the source control for {name}")
        self.rows = cache["rows"]
        if self.rows.keys() != self.docs.keys():
            raise ValueError("Code and playbook candidates must match")
        self.code_bm25 = BM25({k: d["bag"] for k, d in self.rows.items()})
        self.flat_bm25 = BM25(self.docs)

    def score(self, query, mode):
        if mode not in ("code_bm25", "code_dense", "code", "combined", "flat"):
            return super().score(query, mode)
        if mode == "code_bm25":
            return self.code_bm25.score(query)
        if mode == "flat":
            vec = self.vectors.get([query, *self.docs.values()])
            dense = normalize({k: cosine(vec[query], vec[t]) for k, t in self.docs.items()})
            return blend(self.flat_bm25.score(query), dense)
        q = self.vectors.get([query])[query]
        code_dense = normalize({k: cosine(q, row["vec"]) for k, row in self.rows.items()})
        if mode == "code_dense":
            return code_dense
        code = blend(self.code_bm25.score(query), code_dense)
        if mode == "code":
            return code
        kb = super().score(query, "hybrid")
        return {key: (code[key] + kb[key]) / 2 for key in code}


def credit(required, ranked):
    """The first relevant result earns reciprocal rank credit. Complete needs every target."""
    hits = [i for i, key in enumerate(ranked[:3], 1) if key in required]
    return dict(complete=int(required.issubset(ranked[:3])),
                recall=len(required.intersection(ranked[:3])) / len(required),
                top1=int(1 in hits), rr=1 / min(hits) if hits else 0.0)


def aggregate(rows):
    results = {}
    for method in rows[0]["ranked"]:
        scores = [credit(set(row["required"]), row["ranked"][method]) for row in rows]
        results[method] = dict(n=len(scores), complete=sum(s["complete"] for s in scores),
                               recall=mean(s["recall"] for s in scores),
                               top1=sum(s["top1"] for s in scores), mrr3=mean(s["rr"] for s in scores))
    return results


def paired(rows, left="code", right="hybrid"):
    changes = dict(wins=[], losses=[])
    for row in rows:
        req = set(row["required"])
        a, b = [req.issubset(row["ranked"][m][:3]) for m in (left, right)]
        if a != b:
            changes["wins" if b else "losses"].append(f"{row['corpus']}/{row['id']}")
    win, loss = len(changes["wins"]), len(changes["losses"])
    n = win + loss
    # Two-sided exact McNemar test, conditional on discordant outcomes.
    prob = min(1.0, 2 * sum(comb(n, j) for j in range(min(win, loss) + 1)) / 2**n)
    return dict(changes, reference=left, candidate=right, n=len(rows),
                delta_pp=100 * (win - loss) / len(rows), exact_p=prob)


def evaluate():
    prior = Index(union_graph(ORIGINAL))
    expanded = Index(union_graph(EXAMPLES))
    fresh, old = [], []
    for name in EXAMPLES:
        graph, questions = load(name), examples(name)
        check_queries(graph, questions)
        idx = MatchedIndex(name) if name in ADDITIONS else Index(graph)
        for q in questions:
            query = q["query"]
            row = dict(q, corpus=name, kind=q.get("kind", "legacy"))
            if name in ADDITIONS:
                ranked = {}
                for m in ("code_bm25", "code_dense", "code", "flat", "lexical", "hybrid", "routed", "combined"):
                    ranked[m] = top(idx.score(query, m))
                fresh.append(row)
            else:
                ranked = dict(hybrid=top(idx.score(query, "hybrid")),
                              pool3=top(prior.score(query, "hybrid")))
                old.append(row)
            ranked["pool8"] = top(expanded.score(query, "hybrid"))
            row["ranked"] = {m: [k if m.startswith("pool") else f"{name}/{k}" for k in keys]
                             for m, keys in ranked.items()}
            row["required"] = [f"{name}/{k}" for k in q["required"]]
    groups = {"new": fresh, "issues": [r for r in fresh if r["kind"] == "issue"],
              "probes": [r for r in fresh if r["kind"] == "probe"],
              "multi": [r for r in fresh if len(r["required"]) > 1]}
    groups.update({k: [r for r in fresh if r["corpus"] == k] for k in ADDITIONS})
    summary = {key: aggregate(rows) for key, rows in groups.items()}
    summary["original"] = aggregate(old)
    comparisons = {k: paired(v) for k, v in groups.items()}
    for group, rows in groups.items():
        comparisons[f"{group}_combined"] = paired(rows, "code", "combined")
    comparisons["graph_vs_flat"] = paired(fresh, "flat", "hybrid")
    comparisons["parent_embeddings"] = paired(fresh, "hybrid", "routed")
    comparisons["original_pool"] = paired(old, "pool3", "pool8")
    return dict(summary=summary, comparisons=comparisons, queries=fresh + old)


def render(report):
    print("Complete@3     N    Code    Flat  Hybrid  Routed  50/50   Pool8    Hybrid vs code")
    for k, scores in report["summary"].items():
        if k == "original":
            continue
        vals = [scores[t]["complete"] for t in ("code", "flat", "hybrid", "routed", "combined", "pool8")]
        delta = report["comparisons"][k]["delta_pp"]
        print(f"{k:12} {scores['code']['n']:3} " + "".join(f"{v:8}" for v in vals) + f"    {delta:+5.1f} pp")
    old = report["summary"]["original"]
    print(f"Original questions, scoped hybrid {old['hybrid']['complete']}/{old['hybrid']['n']}. "
          f"Pooled search from {old['pool3']['complete']} to {old['pool8']['complete']} complete.")
    print("Code and flat controls use the same MiniLM and BM25 weights as hybrid.")
