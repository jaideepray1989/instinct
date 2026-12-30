# DNN and generative recommendation mechanisms

The [library](data/mechanisms.json) holds 300 DNN and 400 GR records. It is an opt-in research index. The default ranked policy and the earlier paper and trial snapshots are unchanged.

| Family | Topics | Records | Sources |
| --- | ---: | ---: | ---: |
| DNN, including slate ranking, feature interactions and choice | 66 | 300 | 78 |
| GR, including sequence encoders, item decoding, collaborative filtering and retrieval | 69 | 400 | 78 |

The 156 sources include 153 papers and three engineering posts. A source may support several distinct computations. Each record states when it applies, how to compute it, what can fail, and how to test it. The `basis` field separates 610 paper components, five engineering examples and 85 proposed adaptations. The risks and controlled comparisons are research guidance. They carry no observed benchmark score. These are original notes with source locators. Rights to the publications remain with their authors and publishers.

For example, `ds-order-shortfall` sums squared positive deficits. `ds-order-bottleneck` is a proposed variation that penalizes the worst deficit. These give different predictions when several small violations compete against one large violation. Only the former operation is attributed directly to the [order-embeddings paper](https://arxiv.org/abs/1511.06361).

See the [independent validation panel](mechanism_checks/README.md) for the question design, exact evidence matching, and reflection results.

## Query the index

Use the checkout with Python 3.12. Supply a callback which receives one JSON-compatible dictionary and returns a parsed JSON object. Each stage needs a separate reader context. The library performs no downloads, model calls outside that callback, or candidate execution.

```python
from core.memory.mechanisms import MechanismMemory
from examples.researchers.mechanism_memory import DATA


def consult(complete_json):
    memory = MechanismMemory(DATA, complete_json)
    recalled = memory.recall(
        "One plan uses a weighted feature sum. The other uses average slack. "
        "How could we prevent surplus quality from hiding unmet requirements? "
        "Give a controlled comparison and explain a failure condition.",
        family="dnn",
    )
    return memory.reflect(recalled)
```

1. Recall restricts the directory to the requested family. It combines BM25 and sparse word and character similarity using reciprocal rank fusion. The reader sees the entire family directory plus ten suggestions. It chooses up to four records or abstains. The top-ten list puts those selections first and fills the remaining slots from lexical suggestions.
2. Reflection receives the question and the selected records only. It returns `use`, `answer`, `risk` and `check`. The library resolves IDs to the original records, rejects changed packets and attaches a snapshot digest and an answered or abstained status. These checks establish provenance, not scientific truth.
3. The [agent adapter](../researchers/mechanism_memory.py) uses both opening plans and public constraints to formulate the question. The agent can propose one source-linked local implementation, then screen direct and residual compositions against the actual question and both plans. Passing a citation check does not establish that the program implements the idea. Review all program text before exercising any candidate in an isolated environment. The memory never trains, ranks or selects an experiment.

A complete family directory is intended for long-context readers. Smaller readers may need a different retrieval setup, which should be tested separately. The index targets DNN and GR architectural mechanisms. The original historical comparison ledger is separate and is not treated as evidence for these entries.

Run `python -m unittest discover -s tests -p test_mechanisms.py` to verify the record schema, family boundaries, snapshot checks and agent handoff.
