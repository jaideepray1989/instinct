"""A small Python API example. Run python -m examples.audit from the checkout."""

from modelgrove.cli import inference
from modelgrove.graph import examples, load
from modelgrove.grow import assess, discover
from modelgrove.search import Index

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
