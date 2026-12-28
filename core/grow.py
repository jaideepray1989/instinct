"""Mine gaps on discovery queries. Compare a frozen candidate with a paired control."""
import copy
import re
from collections import Counter, defaultdict
from statistics import mean

from .graph import indexes, link, validate
from .search import Index, terms


def canonical(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def check_queries(graph, queries, split=False):
    seen, groups, texts = set(), {}, {}
    if not queries:
        raise ValueError("No labeled queries")
    for q in queries:
        key = str(q["id"])
        text = canonical(q["query"])
        if key in seen or not text or not q["required"] or not set(q["required"]) <= graph["l2"].keys():
            raise ValueError(f"Invalid query, duplicate ID or unknown L2 for {key}")
        seen.add(key)
        if split:
            part = q["split"]
            if part not in ("discovery", "evaluation"):
                raise ValueError("Expected discovery or evaluation")
            if texts.setdefault(text, part) != part or groups.setdefault(q.get("group", text), part) != part:
                raise ValueError("The same question or group appears in both splits")
    if split and set(texts.values()) != {"discovery", "evaluation"}:
        raise ValueError("Provide both discovery and evaluation questions")


def measure(graph, queries, mode="hybrid", vectors=None):
    check_queries(graph, queries)
    idx = Index(graph, vectors)
    results = []
    for q in queries:
        ranked = [k for k, score in idx.rank(q["query"], mode)]
        required = set(q["required"])
        missing = sorted(required.difference(ranked))
        results.append(dict(id=q["id"], ranked=ranked, missing=missing, complete=not missing,
                            recall=1 - len(missing) / len(required)))
    return dict(n=len(results), complete=sum(r["complete"] for r in results),
                recall=mean(r["recall"] for r in results), results=results)


def discover(graph, discovery, mode="hybrid", vectors=None):
    """Cluster incomplete questions by common required playbook. Allow overlapping clusters."""
    if any(q.get("split", "discovery") != "discovery" for q in discovery):
        raise ValueError("Discovery cannot read evaluation queries")
    score = measure(graph, discovery, mode, vectors)
    clusters = defaultdict(list)
    for q, result in zip(discovery, score["results"]):
        if not result["complete"]:
            for anchor in set(q["required"]):
                clusters[anchor].append(q)
    suggestions = []
    for anchor, rows in sorted(clusters.items()):
        counts = Counter(child for row in rows for child in set(row["required"]))
        groups = {q.get("group", canonical(q["query"])) for q in rows}
        suggestions.append(dict(
            anchor=anchor, demand=len(groups), missed_queries=[q["id"] for q in rows],
            children=sorted(counts, key=lambda k: (-counts[k], k)),
            anchor_question=graph["l2"][anchor]["question"],
        ))
    return sorted(suggestions, key=lambda x: (-x["demand"], x["anchor"]))


def extend(graph, proposal):
    """Create a candidate copy. The original graph stays unchanged."""
    node = copy.deepcopy(proposal)
    name = node["id"]
    children = node.pop("children")
    if any(name in graph[layer] for layer in ("l1", "l2", "evidence")):
        raise ValueError(f"Existing node {name}")
    if not name or not children or len(set(children)) != len(children) or not set(children) <= graph["l2"].keys():
        raise ValueError("Provide distinct, existing L2 children")
    candidate = copy.deepcopy(graph)
    candidate["l1"][name] = node
    for child in children:
        link(candidate, name, child, "routes_to", node["question"])
    validate(candidate)
    return candidate


def overlap(a, b):
    return len(a & b) / max(len(a | b), 1)


def compare(graph, candidate, queries, mode, vectors=None):
    before = measure(graph, queries, mode, vectors)
    after = measure(candidate, queries, mode, vectors)
    changes = {"wins": [], "losses": []}
    for left, right in zip(before.pop("results"), after.pop("results")):
        if left["complete"] != right["complete"]:
            changes["wins" if right["complete"] else "losses"].append(left["id"])
    return dict(before=before, after=after, **changes)


def assess(graph, queries, proposal, mode="routed", vectors=None):
    """Conservative default gate. Thresholds are design choices, not learned estimates."""
    check_queries(graph, queries, split=True)
    discovery = [q for q in queries if q["split"] == "discovery"]
    evaluation = [q for q in queries if q["split"] == "evaluation"]
    candidate = extend(graph, proposal)
    children = set(proposal["children"])
    parents, refs = indexes(graph)
    cards = set().union(*(refs[k] for k in children))
    clusters = discover(graph, discovery, mode, vectors)
    demand = max((c["demand"] for c in clusters if c["anchor"] in children), default=0)
    similarity = max(
        max(overlap(set(terms(topic["question"])), set(terms(proposal["question"]))),
            overlap(children, {k for k, keys in parents.items() if name in keys}))
        for name, topic in graph["l1"].items()
    )
    change = compare(graph, candidate, evaluation, mode, vectors)
    checks = {
        "three_playbooks": len(children) >= 3,
        "five_cards": len(cards) >= 5,
        "three_miss_groups_for_one_child": demand >= 3,
        "distinct_parent": similarity < 0.85,
        "complete_at_three_improved": change["after"]["complete"] > change["before"]["complete"],
        "regressions_at_most_one_percent": len(change["losses"]) / len(evaluation) <= 0.01,
    }
    return dict(mode=mode, question=proposal["question"], discovery_n=len(discovery),
                demand=demand, cards=len(cards), similarity=round(similarity, 4),
                evaluation=change, checks=checks, decision="promote" if all(checks.values()) else "hold")


def propose(graph, discovery, mode="lexical", vectors=None, templates=()):
    """Draft questions from required playbooks. Reviewed domain templates take priority."""
    candidates = []
    occupied = set(graph["l1"]) | set(graph["l2"]) | set(graph["evidence"])
    for cluster in discover(graph, discovery, mode, vectors):
        anchor = cluster["anchor"]
        if cluster["demand"] < 3:
            continue
        template = next((t for t in templates if t["id"] not in occupied
                         and anchor in t["children"] and set(t["children"]) <= graph["l2"].keys()), None)
        if template:
            candidate = copy.deepcopy(template)
        else:
            children = cluster["children"]
            if len(children) < 3:
                continue
            # A conservative draft. Its author can replace the label before evaluation.
            name = "decision_" + anchor
            if name in occupied:
                continue
            subject = anchor.removeprefix("inspect_").replace("_", " ")
            candidate = dict(id=name, question=f"What should I check before changing {subject}?",
                             branches=[{"condition": graph["l2"][c]["question"]} for c in children],
                             children=children)
        candidates.append(candidate)
        occupied.add(candidate["id"])
    return candidates
