"""First-party examples for retrieval and experiment memory.

The ranking simulation deliberately gives popularity opposite effects across two
populations. All examples are artificial. No external assets or networks are used.
"""

import inspect
from math import log2, sqrt
from pathlib import Path
from random import Random
from statistics import mean

from .graph import digest, link, validate
from .memory.records import Sources, Trial


def learning_rate(step, peak, warmup):
    """Increase the learning rate linearly before holding it fixed."""
    return peak * min(1.0, (step + 1) / warmup)


def normalize(hidden):
    """Normalize each token by its root mean square activation."""
    scale = sqrt(mean(x * x for x in hidden) + 1e-6)
    return [x / scale for x in hidden]


def causal_mask(position, length):
    """Keep the query token and every earlier key."""
    return [key <= position for key in range(length)]


def valid_keys(tokens, pad):
    """Select all real tokens, including repeated items."""
    return [token != pad for token in tokens]


def recent_history(tokens, width):
    """Bound sequence length at the input of the attention stack."""
    if width <= 0:
        raise ValueError("Window width must be positive")
    return tokens[-width:]


def mixed(row):
    """Use a title score with a fixed popularity bias."""
    return row["title"] + 0.65 * row["pop"]


def description(row):
    """Fuse a second text channel into the baseline score."""
    return mixed(row) + row["desc"]


def no_pop(row):
    """Ablate the popularity bias."""
    return row["title"]


def graph_score(row):
    """Use one noisy neighbor score as a graph feature."""
    return mixed(row) + row["graph"]


def brand(row):
    """Use the brand channel as a weak additive feature."""
    return mixed(row) + 0.2 * row["brand"]


# Question, proposed action, local check, cited function.
SEQUENCE = {
    "lr": (
        "How do I set the learning rate during warmup?",
        "Ramp the learning rate linearly to its peak.",
        "Log the first step and the warmup boundary.",
        learning_rate,
    ),
    "norm": (
        "How can I bound activation scale?",
        "Apply root mean square normalization.",
        "Check zero vectors and rescaled inputs.",
        normalize,
    ),
    "mask": (
        "Which attention keys should each token see?",
        "Use a causal mask before the attention softmax.",
        "Perturb later keys and compare the output.",
        causal_mask,
    ),
    "pad": (
        "Which token IDs should attention ignore?",
        "Remove padding from the admissible keys.",
        "Check that more padding leaves the answer unchanged.",
        valid_keys,
    ),
    "window": (
        "How can I cap attention context length?",
        "Keep the most recent history within a fixed window.",
        "Check the boundary at one token.",
        recent_history,
    ),
}

RANKING = {
    "mixed": (
        "What is the reference title scorer?",
        "Mix the title score with a fixed frequency bias.",
        "Inspect the bias weight on rare candidates.",
        mixed,
    ),
    "description": (
        "Can a description improve item ranking?",
        "Add a description score to the reference.",
        "Ablate the extra text channel.",
        description,
    ),
    "no_pop": (
        "Does popularity bias the ranking?",
        "Remove the popularity term from the reference.",
        "Check both head and tail candidates.",
        no_pop,
    ),
    "graph": (
        "Does a neighbor graph inform the score?",
        "Add a graph feature from adjacent items.",
        "Shuffle neighbors and compare.",
        graph_score,
    ),
    "brand": (
        "Can a brand feature help?",
        "Mix in the brand score with a small weight.",
        "Check gains across repeated seeds.",
        brand,
    ),
}

# Questions about leakage intentionally use vocabulary missing from the first graph.
QUESTIONS = {
    "sequence": [
        ("Avoid leakage during replay", ["mask", "pad", "window"]),
        ("Prevent leakage under truncation", ["mask", "window"]),
        ("Prevent leakage for blank records", ["mask", "pad"]),
        ("Check the activation scale", ["norm"]),
        ("Prevent lookahead leakage", ["mask", "pad", "window"]),
        ("Ramp up the learning rate", ["lr"]),
        ("Which attention keys correspond to padding?", ["pad"]),
        ("Cap context length", ["window"]),
    ],
    "ranking": [
        ("Combine description and brand signals", ["description", "brand"]),
        ("How is the reference title score computed?", ["mixed"]),
        ("Compare graph and popularity effects", ["graph", "no_pop"]),
        ("Ablate the popularity term", ["no_pop"]),
        ("What does the neighbor graph contribute?", ["graph"]),
        ("Which description score improves ranking?", ["description"]),
    ],
}


def questions(name):
    queries = QUESTIONS[name]
    return [
        {
            "id": f"{name}-{i + 1}",
            "query": q,
            "required": list(keys),
            "split": "discovery" if i < len(queries) // 2 else "evaluation",
        }
        for i, (q, keys) in enumerate(queries)
    ]


def _tutorial_span(first, last):
    path = Path(__file__).resolve()
    span = Sources(path.parent).cite(path.name, first, last)
    # The wheel installs this file under instinct_core/, but ledgers cite the checkout.
    return dict(span, path=f"core/{path.name}")


def citation(fn):
    lines, first = inspect.getsourcelines(fn)
    return _tutorial_span(first, first + len(lines) - 1)


def catalog(name):
    """Derive real file and line fingerprints from the installed tutorial module."""
    decisions = {"sequence": SEQUENCE, "ranking": RANKING}[name]
    revision = digest(Path(__file__).read_bytes())
    g = {
        "repo": "Instinct tutorial",
        "commit": revision,
        "source_sha256": {},
        "l1": {},
        "l2": {},
        "evidence": {},
        "edges": [],
        "reverse_edge_indices": {},
    }
    if name == "sequence":
        routes = {
            "fit": ("How should optimization start?", ["lr", "norm"]),
            "input": ("Which inputs are valid?", ["pad", "norm"]),
            "context": ("How should the model read context?", ["mask", "window"]),
        }
    else:
        routes = {
            "text": ("Which text features are available?", ["mixed", "description"]),
            "metadata": (
                "What metadata can inform a prediction?",
                ["brand", "graph", "no_pop"],
            ),
        }
    for key, (topic, children) in routes.items():
        g["l1"][key] = {"id": key, "question": topic}
        for child in children:
            link(g, key, child, "routes_to", topic)
    for key, (question, action, check, fn) in decisions.items():
        g["l2"][key] = {
            "id": key,
            "question": question,
            "answer": fn.__doc__,
            "action": action,
            "check": check,
        }
        span = citation(fn)
        g["source_sha256"][span["path"]] = span["sha256"]
        card = "source_" + key
        g["evidence"][card] = {
            "id": card,
            "title": fn.__name__,
            "claim": fn.__doc__,
            "limit": "Illustrative implementation. Evaluate on your own task.",
            "spans": [span],
        }
        link(g, key, card, "supported_by", "Local implementation")
        if key in ("mask", "pad"):
            # These functions apply to every token. Their bounds are independent
            # of the window size. Cite only the corresponding return expression.
            last = span["last"]
            boundary = _tutorial_span(last, last)
            note = "boundary_" + key
            g["evidence"][note] = {
                "id": note,
                "title": "Boundary condition",
                "claim": (
                    "A key at the query position is admissible."
                    if key == "mask"
                    else "The padding ID must be distinct from real tokens."
                ),
                "limit": "Apply both filters before normalizing attention weights.",
                "spans": [boundary],
            }
            link(g, key, note, "qualified_by", "Mask boundary")
    validate(g)
    return g


def validation(seed, model, population):
    """NDCG@10 for one relevant item per synthetic slate.

    The two scorer labels are toy proxies for different title-noise levels.
    All interventions see the same twenty candidate rows on each of 128 queries.
    """
    rng = Random(seed)
    noise = {"dnn": 0.2, "gr": 0.5}[model]
    bias = {"synthetic-tail": -0.7, "synthetic-head": 0.9}[population]
    totals = {key: [] for key in RANKING}
    for _ in range(128):
        slate = []
        for _ in range(20):
            title, desc, pop, graph, brand_score, error = [
                rng.uniform(-1, 1) for _ in range(6)
            ]
            relevance = title + desc + bias * pop
            slate.append(
                {
                    "title": title + noise * error,
                    "desc": desc,
                    "pop": pop,
                    "graph": graph,
                    "brand": brand_score,
                    "relevance": relevance,
                }
            )
        positive = max(slate, key=lambda item: item["relevance"])
        for key, (_, _, _, score) in RANKING.items():
            rank = sorted(slate, key=score, reverse=True).index(positive) + 1
            totals[key].append(1 / log2(1 + rank) if rank <= 10 else 0.0)
    return {key: round(mean(values), 10) for key, values in totals.items()}


def trials():
    measurement = citation(validation)
    measurement["kind"] = "measurement"
    spans = {k: citation(fn) for k, (_, _, _, fn) in RANKING.items()}
    for dataset in ("synthetic-tail", "synthetic-head"):
        for model in ("dnn", "gr"):
            for seed in (7, 13, 31):
                scores = validation(seed, model, dataset)
                run = f"tutorial/{dataset}/{model}/{seed}"
                for step, (key, (_, action, _, _)) in enumerate(RANKING.items(), 1):
                    yield Trial(
                        id=f"{run}/{key}",
                        run=run,
                        step=step,
                        study="tutorial",
                        dataset=dataset,
                        model=model,
                        seed=seed,
                        split_id="simulation-v1",
                        ordered=False,
                        hypothesis=action,
                        score=scores[key],
                        config={"edit": key},
                        conditions={"slates": 128, "candidates": 20},
                        baseline=f"{run}/mixed" if key != "mixed" else None,
                        sources=[spans[key], measurement],
                        playbooks=[f"ranking/{key}"],
                    )
