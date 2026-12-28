"""Paired retrieval evaluation with identical source targets and a fixed three-result budget."""

import inspect
from math import comb
from statistics import mean

from .graph import EXAMPLES, examples, load, union_graph
from .grow import check_queries
from .search import BM25, Index, cosine, normalize, order
from .tutorial import RANKING, SEQUENCE


def top(scores):
    return [k for k in order(scores)[:3] if scores[k] > 0]


def blend(lexical, dense):
    return {k: 0.4 * lexical[k] + 0.6 * dense[k] for k in lexical}


class MatchedIndex(Index):
    """Score local tutorial functions and their decision cards on identical IDs."""

    def __init__(self, name, vectors=None):
        if name not in EXAMPLES:
            raise ValueError(
                "Matched code search requires one of " + ", ".join(EXAMPLES)
            )
        super().__init__(load(name), vectors)
        decisions = {"sequence": SEQUENCE, "ranking": RANKING}[name]
        self.code = {k: inspect.getsource(row[-1]) for k, row in decisions.items()}
        if self.code.keys() != self.docs.keys():
            raise ValueError("Code and playbook candidates must match")
        self.code_bm25 = BM25(self.code)
        self.flat_bm25 = BM25(self.docs)

    def score(self, query, mode):
        if mode not in ("code_bm25", "code_dense", "code", "combined", "flat"):
            return super().score(query, mode)
        if mode == "code_bm25":
            return self.code_bm25.score(query)
        if mode == "flat":
            vec = self.vectors.get([query, *self.docs.values()])
            dense = normalize(
                {k: cosine(vec[query], vec[t]) for k, t in self.docs.items()}
            )
            return blend(self.flat_bm25.score(query), dense)
        vec = self.vectors.get([query, *self.code.values()])
        code_dense = normalize(
            {k: cosine(vec[query], vec[t]) for k, t in self.code.items()}
        )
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
    return {
        "complete": int(required.issubset(ranked[:3])),
        "recall": len(required.intersection(ranked[:3])) / len(required),
        "top1": int(1 in hits),
        "rr": 1 / min(hits) if hits else 0.0,
    }


def aggregate(rows):
    results = {}
    for method in rows[0]["ranked"]:
        scores = [credit(set(row["required"]), row["ranked"][method]) for row in rows]
        results[method] = {
            "n": len(scores),
            "complete": sum(s["complete"] for s in scores),
            "recall": mean(s["recall"] for s in scores),
            "top1": sum(s["top1"] for s in scores),
            "mrr3": mean(s["rr"] for s in scores),
        }
    return results


def paired(rows, left="code", right="hybrid"):
    changes = {"wins": [], "losses": []}
    for row in rows:
        req = set(row["required"])
        a, b = [req.issubset(row["ranked"][m][:3]) for m in (left, right)]
        if a != b:
            changes["wins" if b else "losses"].append(f"{row['corpus']}/{row['id']}")
    win, loss = len(changes["wins"]), len(changes["losses"])
    n = win + loss
    # Two-sided exact McNemar test, conditional on discordant outcomes.
    prob = min(1.0, 2 * sum(comb(n, j) for j in range(min(win, loss) + 1)) / 2**n)
    return dict(
        changes,
        reference=left,
        candidate=right,
        n=len(rows),
        delta_pp=100 * (win - loss) / len(rows),
        exact_p=prob,
    )


def evaluate():
    pool = Index(union_graph())
    rows = []
    for name in EXAMPLES:
        questions = examples(name)
        idx = MatchedIndex(name)
        check_queries(idx.graph, questions)
        for q in questions:
            query = q["query"]
            ranked = {}
            for m in (
                "code_bm25",
                "code_dense",
                "code",
                "flat",
                "lexical",
                "hybrid",
                "routed",
                "combined",
            ):
                ranked[m] = [f"{name}/{key}" for key in top(idx.score(query, m))]
            ranked["pooled"] = top(pool.score(query, "hybrid"))
            row = dict(q, corpus=name, ranked=ranked)
            row["required"] = [f"{name}/{k}" for k in q["required"]]
            rows.append(row)
    groups = {name: [r for r in rows if r["corpus"] == name] for name in EXAMPLES}
    groups["all"] = rows
    groups["multi"] = [r for r in rows if len(r["required"]) > 1]
    summary = {key: aggregate(group) for key, group in groups.items()}
    comparisons = {name: paired(group) for name, group in groups.items()}
    comparisons["combined"] = paired(rows, "code", "combined")
    comparisons["graph_vs_flat"] = paired(rows, "flat", "hybrid")
    comparisons["parent_embeddings"] = paired(rows, "hybrid", "routed")
    comparisons["pooled_search"] = paired(rows, "hybrid", "pooled")
    return {"summary": summary, "comparisons": comparisons, "queries": rows}


def render(report):
    print(
        "Complete@3     N    Code    Flat  Hybrid  Routed  50/50  Pooled    Hybrid vs code"
    )
    for k, scores in report["summary"].items():
        vals = [
            scores[t]["complete"]
            for t in ("code", "flat", "hybrid", "routed", "combined", "pooled")
        ]
        delta = report["comparisons"][k]["delta_pp"]
        print(
            f"{k:12} {scores['code']['n']:3} "
            + "".join(f"{v:8}" for v in vals)
            + f"    {delta:+5.1f} pp"
        )
    print(
        "Illustrative questions. The offline controls use BM25 and character and word features."
    )
