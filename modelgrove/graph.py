"""Read, check and extend a PriorMap-compatible graph without importing target code."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

CATALOG = EXAMPLES = ("sequence", "ranking")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def load(name):
    if name in CATALOG:
        from .tutorial import catalog

        return catalog(name)
    graph = json.loads(read_json(name))
    validate(graph)
    return graph


def save(path, data):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)
        fp.write("\n")


def examples(name):
    from .tutorial import questions

    if name not in CATALOG:
        raise ValueError(f"No built-in tutorial named {name}")
    return questions(name)


def link(graph, source, target, relation, reason):
    graph["reverse_edge_indices"].setdefault(target, []).append(len(graph["edges"]))
    graph["edges"].append(
        {"source": source, "target": target, "relation": relation, "reason": reason}
    )


def indexes(graph):
    parents, refs = defaultdict(set), defaultdict(set)
    for edge in graph["edges"]:
        src, dst = edge["source"], edge["target"]
        if edge["relation"] == "routes_to":
            parents[dst].add(src)
        else:
            refs[src].add(dst)
    return parents, refs


def validate(g):
    """Reject dangling edges, empty routes and ungrounded playbooks."""
    ids = set()
    for layer in ("l1", "l2", "evidence"):
        if not g.get(layer):
            raise ValueError(f"Missing or empty {layer}")
        for key, node in g[layer].items():
            if key != node["id"] or key in ids:
                raise ValueError(f"Inconsistent or duplicate node ID {key}")
            ids.add(key)
            fields = {
                "l1": ("question",),
                "l2": ("question", "answer", "action", "check"),
                "evidence": ("title", "claim", "limit", "spans"),
            }[layer]
            if not all(node.get(f) for f in fields):
                raise ValueError(f"Incomplete {layer} node {key}")
    used = set()
    for edge in g["edges"]:
        rel = edge["relation"]
        if rel == "routes_to":
            first, second = "l1", "l2"
        elif rel in ("supported_by", "qualified_by", "motivated_by"):
            first, second = "l2", "evidence"
        else:
            raise ValueError(f"Unknown relation {rel}")
        if edge["source"] not in g[first] or edge["target"] not in g[second]:
            raise ValueError(f"Invalid {rel} edge {edge}")
        used.add(edge["source"])
    parents, refs = indexes(g)
    if (
        set(parents) != set(g["l2"])
        or set(refs) != set(g["l2"])
        or not used.issuperset(g["l1"])
    ):
        raise ValueError(
            "Every L1 must route to L2 and every L2 must have a parent and evidence"
        )
    if set().union(*refs.values()) != set(g["evidence"]):
        raise ValueError("Unlinked evidence")
    for card in g["evidence"].values():
        for s in card["spans"]:
            if (
                s["first"] < 1
                or s["last"] < s["first"]
                or not s["path"]
                or not re.fullmatch("[0-9a-f]{64}", s["span_sha256"])
            ):
                raise ValueError(f"Invalid evidence span in {card['id']}")


def verify(g, root):
    """Verify both the whole-file fingerprint and each cited line range."""
    root = Path(root).resolve()
    legacy = g.get("digest_scheme") == "normalized-text-v1"

    def fingerprint(data):
        if legacy:
            data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n").rstrip(b"\n")
        return digest(data)

    cache = {}
    for card in g["evidence"].values():
        for span in card["spans"]:
            path = span["path"]
            if path not in cache:
                src = (root / path).resolve()
                if not src.is_relative_to(root) or Path(path).is_absolute():
                    raise ValueError("Evidence path outside checkout")
                data = src.read_bytes()
                if fingerprint(data) != g["source_sha256"][path]:
                    raise ValueError(f"Source changed: {path}")
                cache[path] = data.decode("utf-8").splitlines()
            lo, hi = span["first"], span["last"]
            lines = cache[path]
            text = "\n".join(lines[lo - 1 : hi])
            if hi > len(lines) or fingerprint(text.encode()) != span["span_sha256"]:
                raise ValueError(f"Stale citation in {card['id']}")
    return len(cache)


def union_graph(names=EXAMPLES):
    """Merge scoped graphs for a corpus-wide search, keeping all identifiers distinct."""
    g = {
        "repo": "all",
        "l1": {},
        "l2": {},
        "evidence": {},
        "edges": [],
        "reverse_edge_indices": {},
    }
    for name in names:
        if name not in CATALOG:
            raise ValueError(f"Unknown corpus {name}")
        part = load(name)
        for layer in ("l1", "l2", "evidence"):
            for key, value in part[layer].items():
                node_id = f"{name}/{key}"
                if node_id in g[layer]:
                    raise ValueError(f"Repeated graph {name}")
                g[layer][node_id] = dict(
                    value, id=node_id, repository=part["repo"], revision=part["commit"]
                )
        for edge in part["edges"]:
            link(
                g,
                f"{name}/{edge['source']}",
                f"{name}/{edge['target']}",
                edge["relation"],
                edge.get("reason", ""),
            )
    validate(g)
    return g
