"""Matched architecture proposals. The only memory calls are recall and reflect."""

import random
from pathlib import Path

from core.memory.expanded import ExpandedMemory
from core.search import BM25, order

from .suite import EDITS

LIBRARY = Path(__file__).resolve().parents[2] / "examples/research_memory/data"
MECHANISMS = {
    "experts": "dx-multi-gate",
    "static": "dx-static-expert",
    "masks": "dx-task-masks",
    "stitch": "dx-stitch-mix",
    "conditional": "dx-esmm-product",
    "transfer": "dx-ait-transfer",
    "detached": "dx-ait-stop",
    "rivals": "ds-deepset-exclusive",
    "normalize": "ds-pna-flat",
    "gate": "dx-gate-hidden",
    "residual": "dx-mask-residual",
}
REVIEWED = {value: key for key, value in MECHANISMS.items()}


def available(task):
    return tuple(m for m in MECHANISMS if m != "conditional" or task.nested)


def query(task, opening):
    base = (
        f"Jointly rank {task.left.replace('_', ' ')} and {task.right.replace('_', ' ')}. "
        f"Two proposed architectures are {opening[0]} and {opening[1]}. "
        "Find complementary ranking objectives with task-specific prediction functions. "
    )
    if task.nested:
        return (
            base
            + "Click probability and conditional conversion on all impressions form a joint event."
        )
    context = {
        "retail": "Popular products may get many views but few buyers. Consider transfer between task towers when purchases are sparse.",
        "news": "Audience votes and replies value different story features. Consider task masks on shared ranking features.",
        "delivery": "Shipping delays and customer complaints have shared and separate causes. Consider task-specific gates over experts.",
    }
    if task.domain in context:
        return base + context[task.domain]
    if task.domain == "web":
        return (
            base
            + "Consider document context, list dispersion and asymmetric sharing between towers."
        )
    return (
        base
        + "Click and satisfaction may conflict. Learn task-specific mixing of shared experts or hidden masks."
    )


class Reader:
    """A deterministic lexical reader, constrained to programs the runner implements."""

    def __init__(self, task, opening):
        self.allowed = {MECHANISMS[x] for x in available(task) if x not in opening}

    def __call__(self, packet):
        if "directory" in packet:
            docs = {}
            for line in packet["directory"].splitlines():
                fields = line.split(" | ")
                if len(fields) == 6 and fields[1] in ("dnn", "gr"):
                    docs[fields[0]] = " ".join(fields[3:])
            scores = BM25(docs).score(packet["questions"]["q"])
            return {
                "q": [k for k in order(scores) if k in self.allowed and scores[k] > 0][
                    :4
                ]
            }
        case = packet["cases"]["q"]
        # Use just the scoped evidence. Reject inapplicable funnel assumptions.
        evidence = case["evidence"]
        use = [
            k
            for k, r in evidence.items()
            if k in self.allowed
            and r["family"] == "dnn"
            and (k != "dx-esmm-product" or "joint event" in case["question"])
        ]
        return {
            "q": {
                "use": use,
                "answer": " ".join(evidence[k]["operator"] for k in use) or "Abstain.",
                "check": " ".join(evidence[k]["risk"] for k in use)
                or "Check task compatibility.",
            }
        }


def adapt(task, opening, memory):
    token = memory.recall(query(task, opening))
    reflection = memory.reflect(token)
    candidates = []
    for source, record in reflection["evidence"].items():
        # Adapt to a concrete two-head implementation, then check task compatibility.
        architecture = REVIEWED.get(source)
        if (
            architecture in available(task)
            and architecture not in opening
            and record["id"] == source
            and record["family"] == "dnn"
        ):
            candidates.append(architecture)
    receipt = {
        "question": reflection["question"],
        "snapshot": reflection["snapshot"],
        "recall": list(token.evidence),
        "used": [MECHANISMS[m] for m in candidates],
        "check": reflection["check"],
    }
    return candidates, receipt


def schedule(task, draw, factory=ExpandedMemory):
    """Only the proposal order changes. The control has every implementation."""
    rng = random.Random(f"tradeoff:{task.name}:{draw}")
    plain = rng.sample(available(task), EDITS)
    opening = plain[:2]
    candidates, receipt = adapt(task, opening, factory(LIBRARY, Reader(task, opening)))

    def complete(n):
        result = list(plain[:n])
        for model in candidates + plain[n:]:
            if len(result) == EDITS:
                break
            if model not in result:
                result.append(model)
        return result

    return {
        "shared": [],
        "plain": plain,
        "ranked": complete(5),
        "guided": complete(2),
    }, receipt
