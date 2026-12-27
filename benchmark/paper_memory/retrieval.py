"""Compile checked, line-cited arXiv notes into ordinary Instinct knowledge graphs."""

import json
from pathlib import Path

from modelgrove import graph, reflect

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "plan.json").read_text())
CARDS = ROOT / "papers.jsonl"
LABELS = {
    "gr": "generative retrieval and sequential recommendation",
    "dnn": "dense ranking networks",
    "sets": "unordered sets",
    "slm": "small language models",
    "vision": "convolutional vision models",
    "temporal": "time series models",
    "tabular": "tabular neural networks",
}


def compile_graphs():
    corpus = CARDS.read_bytes()
    graphs = {}
    for family, topic in LABELS.items():
        route = family + "/research"
        graphs[family] = {
            "repo": "literature-" + family,
            "l1": {
                route: {
                    "id": route,
                    "question": f"Which architectural changes should I test for {topic}?",
                }
            },
            "l2": {},
            "evidence": {},
            "edges": [],
            "reverse_edge_indices": {},
            "source_sha256": {CARDS.name: graph.digest(corpus)},
        }
    for n, line in enumerate(corpus.splitlines(), 1):
        row = json.loads(line)
        family = row["family"]
        g = graphs[family]
        paper = f"{row['arxiv']}v{row['version']}"
        key = f"{family}/{paper}"
        ref = f"arxiv/{paper}"
        if key in g["l2"]:
            raise ValueError(f"Duplicate {key}")
        g["l2"][key] = {
            "id": key,
            "question": row["question"],
            "answer": row["insight"],
            "action": row["question"],
            "check": row["check"],
        }
        g["evidence"][ref] = {
            "id": ref,
            "title": row["title"],
            "claim": row["insight"],
            "limit": row["limit"],
            "url": "https://arxiv.org/abs/" + paper,
            "spans": [
                {
                    "path": CARDS.name,
                    "first": n,
                    "last": n,
                    "span_sha256": graph.digest(line),
                }
            ],
        }
        graph.link(g, family + "/research", key, "routes_to", "Same model family.")
        graph.link(
            g,
            key,
            ref,
            "motivated_by",
            "Curated interpretation of the paper abstract. Test transfer locally.",
        )
    for g in graphs.values():
        graph.validate(g)
        graph.verify(g, ROOT)
    return graphs


def path(family):
    # A checkout-independent relative name also keeps Reflect packet IDs portable.
    return Path("benchmark/paper_memory/graphs") / (family + ".json")


def check_graphs():
    for family, g in compile_graphs().items():
        if graph.load(path(family)) != g:
            raise ValueError(f"Stale literature graph for {family}")


def review(task, decision=None):
    description = f"{task.title} {task.problem} {' '.join(task.choices)}"
    return reflect(
        description,
        graph=path(task.family),
        dataset=task.id,
        model=task.family,
        metric=task.metric,
        direction="min" if task.metric in ("rmse", "nll") else "max",
        k=PLAN["top_k"],
        mode="review",
        decision=decision,
    )


def notes(task):
    # Neither the automatic policy recommendation nor any task outcome is exposed.
    return {
        f"p{n}": f"{c['id']} · {c['guidance']} Limit: {c['evidence'][0]['limit']} Test: {c['check']}"
        for n, c in enumerate(review(task)["candidates"], 1)
    }


def attribution(task, proposal):
    packet = review(task)
    choices = {f"p{n}": c["id"] for n, c in enumerate(packet["candidates"], 1)}
    choice = None if proposal["tag"] == "-" else choices[proposal["tag"]]
    decision = {
        "packet_id": packet["packet_id"],
        "choice": choice,
        "why": proposal["why"],
        "check": proposal["check"],
    }
    return review(task, decision)["decision"]


if __name__ == "__main__":
    for family, g in compile_graphs().items():
        graph.save(path(family), g)
    check_graphs()
