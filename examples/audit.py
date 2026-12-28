"""A small Python API example. Run python -m examples.audit from the checkout."""

from core.cli import inference
from core.graph import examples, load
from core.grow import assess, discover
from core.search import Index

if __name__ == "__main__":
    graph, rows = load("sequence"), examples("sequence")
    match = Index(graph).ask("How do I change the learning rate?", k=1)[0]
    print(match["playbook"]["answer"])
    for card in match["evidence"]:
        span = card["spans"][0]
        print(card["title"], span["path"], span["first"], span["last"])
    discovery = [row for row in rows if row["split"] == "discovery"]
    print(discover(graph, discovery, mode="lexical")[0])
    print(assess(graph, rows, inference())["decision"])
