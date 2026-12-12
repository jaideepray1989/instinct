"""Check scanner coverage using full Python source snapshots under ROOT/NAME."""
import sys
from collections import defaultdict
from pathlib import Path

from modelgrove.graph import ADDITIONS, examples, indexes, load, verify
from modelgrove.harvest import harvest


def audit(name, root):
    graph = load(name)
    verify(graph, root)
    if (root / ".git").exists():
        raise ValueError("Expected the Python-only snapshot from scripts.snapshots")
    draft = harvest(root)
    verify(draft, root)
    hits = defaultdict(set)
    for card in draft["evidence"].values():
        for span in card["spans"]:
            hits[span["path"]].add(span["first"])
    _, refs = indexes(graph)
    reached = set()
    for key, ids in refs.items():
        for card in ids:
            for span in graph["evidence"][card]["spans"]:
                if hits[span["path"]].intersection(range(span["first"], span["last"] + 1)):
                    reached.add(key)
    questions = examples(name)
    complete = sum(set(q["required"]) <= reached for q in questions)
    return dict(python_files=sum(1 for _ in root.rglob("*.py")), draft_cards=len(draft["evidence"]),
                reached=len(reached), targets=len(refs), complete=complete, n=len(questions),
                missed=sorted(set(refs) - reached))


if __name__ == "__main__":
    for key in ADDITIONS:
        print(key, audit(key, Path(sys.argv[1]) / key))
