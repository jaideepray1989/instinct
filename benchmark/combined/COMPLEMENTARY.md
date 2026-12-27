# Complementary generation for ML architecture research

[Four-policy results and reproducible scorecard](../../results/complementary/README.md)

Given an independent draft, find an important assumption shared by its ideas and propose an experiment that could reveal what the draft overlooks. Keep the original lead. Check practical constraints before considering novelty.

[Coverage](../../modelgrove/memory/coverage.py) · [Retrieval](../../modelgrove/memory/transfer.py) · [Decision rule](../../modelgrove/memory/complementary.py) · [Benchmarks](complementary.py) · [Scoring](../../modelgrove/memory/utility.py)

## Try it

From the repository root, run this example with Python 3.10 or newer. The example uses illustrative, prewritten suggestions and makes no network call.

```sh
python -m benchmark.combined.reserve --demo
```

The demo preserves the original five plans and adds one GRU experiment. Its premise is that pooled product histories discard the order of purchases. Increasing the width of a pooled representation leaves that information unavailable.

## Generate a reserve

Use the [CPU benchmark dependencies](../autoresearch/requirements.txt) for the packet builders. They can combine the local paper archive with earlier validation results. The researcher can be a person or an external model. The callback receives a prompt and a copy of the packet. It must return the review structure below.

```python
from benchmark.combined.complementary import plan
from modelgrove.memory.complementary import generate

packet = plan(
    task="catalog-sequence",
    family="gr",
    track="quality",
    question="Improve next-item ranking given five ordered purchases. Keep width fixed.",
    draft=[
        "Tie item embeddings", "Add a pooled readout head",
        "Rebalance output groups", "Normalize the pooled vector",
        "Add item popularity as a feature",
    ],
)

def author(prompt, packet):
    # An illustrative response. Supply your model or human reviewer here.
    return {
        "gap": "The draft ignores event order, which may distinguish purchases of accessories.",
        "transfer": "The task gives ordered histories. A recency effect remains unmeasured.",
        "candidates": [
            {"text": "Use a width-matched GRU over all five purchases.",
             "scores": [4, 4, 1, 4, 4], "source": "Q"},
            {"text": "Fit a single exponential decay for recency pooling.",
             "scores": [3, 3, 1, 3, 4], "source": "Q"},
            {"text": "Use dimensionwise maximum pooling instead of averaging.",
             "scores": [2, 2, 1, 2, 4], "source": "Q"},
        ],
    }

result = generate(packet, author)
assert result["reserve"].startswith("Use a width-matched GRU")
assert result["original"] == tuple(packet["draft"])
```

For file-based use, pass the JSON arguments of `plan` to `python -m benchmark.combined.reserve --prepare` on standard input. Supply a review in the resulting JSON object's `review` field and pipe that object to `python -m benchmark.combined.reserve`. The output contains both the original list and the selected list. Keep evaluator labels out of the input.

## Evidence and transfer

1. Tag the proposed interventions and earlier attempts separately. A tag is a lexical hint. It can miss synonyms or include a mechanism that a proposal rejects.
2. Retrieve relevant paper cards and observations, favoring mechanisms absent from the draft and history. Rank by normalized BM25 relevance plus 0.4 for a missing mechanism or a regression on an already mentioned mechanism, and 0.2 for the same family. Look for adverse examples as well as successes. Limit each donor task to one example.
3. Show up to two paper cards, one within-family positive and one adverse experiment, and a cross-family win. L denotes a paper, D another dataset, T a local comparison and Q the task description alone. Do not treat an analogy as a local effect. The author explains why it applies or declines to use it.
4. For a quality plan, pass an `ExperimentMemory` as `memory`, a `study` name and the released snapshot index as `as_of`. Pass any target arXiv identifiers without version suffixes in `excluded`. The caller supplies the relevant family and known exclusions. Performance plans omit quality measurements. Keep target aliases in exposure metadata.
5. For Discovery, call `discovery(run, through=4, draft=[p1, p2], memory=db, study=name, as_of=snapshot)`. Use `through=6` for the final decision. Prepare the ledger independently for each policy, ingesting only released rounds from [paired validation records](EXPERIENCE.md). Never ingest hidden results during search.

## Decision and budgets

Each candidate receives five integer ratings from 0 to 4. A weighted average of 4 is worth 100 points.

| Rating | Weight | Question |
|---|---:|---|
| Applicability | 30% | Does it address the actual bottleneck? |
| Complementarity | 25% | Would the intervention test a different explanation? |
| Evidence | 20% | How directly does the cited evidence apply? |
| Information gain | 15% | Would a negative result narrow the remaining explanations? |
| Feasibility | 10% | Can it run within the stated constraints? |

Require at least 3 on applicability, complementarity and feasibility, and at least 65 points overall. Q can support at most 1 on evidence. The earliest candidate wins ties. The selector abstains when none qualify. These are fixed heuristics. The code checks ratings, source availability, and exact duplicates after case and whitespace normalization. The author assesses semantic duplication, transfer, constraints and actual scientific merit.

- **One-shot plans** preserve the five original ideas and their order. Evaluate one optional reserve separately. `utility(original_hits, reserve_hit)` credits recovery only if none of the originals matched a winner. A missed match is not evidence of a failed training run.
- **Hard Discovery** keeps six edits in three pairs. Before a practical stall, run the independent pair. On a stall keep the first experiment and offer the reserve for the second slot. Retain the independent second idea on abstention. The reserve does not grant another training run. If the prefix changes, draft the next pair from its own feedback. See the [selection and refit rules](../autoresearch/SCORING.md#hard-discovery).

Log the original ideas, retrieved sources, gap, transfer rationale, unselected candidates, scores, outcome and incremental utility. New validation evidence becomes available at the next synchronized snapshot. The weights stay fixed during evaluation.
