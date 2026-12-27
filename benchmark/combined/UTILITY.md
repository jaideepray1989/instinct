# Utility ranking for architecture experiments

Utility ranking is an optional second step after evidence screening. It asks whether similar interventions helped in earlier experiments. It changes which eligible idea to try. It leaves experiment budgets, model weights and the final validation selector alone.

[Six-policy comparison and learning curve](../../results/utility/README.md) · [Ranker](../../modelgrove/memory/utility_ranker.py) · [Discovery and proposal adapter](utility_ranking.py)

To compare the reserve directly with the independent idea it would replace, see the [unified selection results](../../results/unified/README.md). Use the [unified adapter](unified.py) with a separate ledger and pass `credit_all=True` to `snapshot` to learn from each completed edit. The three policy names are `unified`, `uncertainty` and `exploration`. The default ledger still credits only interventions applied through memory.

## Rank two eligible alternatives

This example needs only Python and the source checkout. Two past tasks tried the same intervention. One regressed and one was inconclusive.

```python
from modelgrove.memory.utility_ranker import Application, rerank

events = [
    Application("catalog-a", "gr", "pooling", -1),
    Application("catalog-b", "gr", "pooling", 0),
]
eligible = [
    {"mechanism": "pooling", "base": 0.30},
    {"mechanism": "sequence", "base": 0.28},
]
ranked = rerank(
    eligible, events, policy="contextual", target="catalog-c",
    family="gr", key="T6", seed=4219,
)
print([(r["mechanism"], round(r["score"], 3)) for r in ranked])
# [('sequence', 0.28), ('pooling', 0.231)]
```

Use the returned `index` to select from the screened list. Save each candidate's base score, bonus, prior task counts and exploration flag before fitting it. Callers of the lower-level `rerank` API must supply the eligible list themselves.

## What the ranker learns

Calculate signed improvements on matched validation seeds relative to the best model entering the pair. For a loss use the previous loss minus the new loss. For NDCG use the new score minus the previous score.

* Award +1 if both changes are positive and their mean reaches the practical margin. Award −1 for the corresponding regression. Otherwise award 0.
* Attribute the result only to an intervention actually tried through memory. Skip incomplete and failed measurements. A citation, an unused suggestion and a later successful edit earn no credit.
* For each mechanism, average rewards within each donor task. Exclude the target and any donor exposed to the target. Let `S` be the sum of those task votes and `N` the number of tasks. Use `s` and `n` for the same quantities within the target family.

```text
global utility      = S / (N + 4)
contextual utility  = (s + 4 × global utility) / (n + 4)
ranking score       = evidence score + 0.25 × utility
```

The four pseudo-observations dampen extreme estimates from sparse experience. With no history both utilities are zero. The global estimate includes the same-family votes. These settings are fixed experimental choices. The score is a ranking preference, with no probability interpretation.

| `policy` | Decision |
|---|---|
| `plain` | Keep the independent drafts. |
| `evidence` | Choose by evidence score alone. |
| `global` | Add the cross-family estimate. |
| `contextual` | Add the family estimate smoothed toward global utility. |
| `explore` | Use contextual scoring. With 20% probability when multiple options qualify, choose uniformly among mechanisms tied for the fewest prior tasks, counting each eligible option once. |
| `shuffled` | Permute the contextual bonuses among eligible options while keeping each evidence score fixed. This controls for whether bonus assignment adds information. |

## Integrate the benchmark adapter

Install the [CPU dependencies](../autoresearch/requirements.txt) for these entry points. Start a separate `ExperimentMemory` and `Snapshot()` per policy and order. Keep the test workloads outside the researcher's environment.

1. Run the independent opening pair on top of the supplied starter and incumbent. For each completed edit record its `hypothesis` and `mechanism`. Before each later pair, prepare two ordered independent ideas followed by eligible alternatives. Each alternative needs a `hypothesis`, `mechanism` and specific `reason`. Keep the program source with the idea.
2. Call `discovery(run, edits, slate, facts, policy=policy, seed=seed)` after trials 4 and 6. The adapter checks whether the last pair failed to improve on its entering leader by the practical margin. It rejects duplicate ideas, mechanisms that already materially regressed locally and options without a compatible source.
3. For each option the strongest eligible source determines its base score. The terms are 0.20 for matching family, 0.20 times normalized BM25 relevance to the task, 0.20 times the Jaccard overlap of description and idea tokens, and 0.05 for a measured observation. A stronger conflicting measurement blocks the idea. The adapter uses broad mechanism tags. Inspect the source before treating it as scientific support.
4. If `decision["picked"]` is an integer, retain the first draft and use `slate[2 + decision["picked"]]` for the second slot. Record `applied=decision["source"]` on that intervention. If the result is `None`, run both drafts. Each pair consumes exactly two edits.
5. Lock the selection by validation after all six edits. Call `cut = publish(ledger, run, edits, study=name)` followed by `facts = facts.extend(snapshot(ledger, study=name, as_of=cut, dataset=run["task"]))` exactly once per completed task. Use that snapshot for subsequent tasks. Never publish test outcomes.

For research plans call `plan(facts, task=..., family=..., question=..., draft=..., choices=..., track=..., earlier_hits=..., policy=..., seed=...)`. Pass exactly five drafts and only prior first-choice hit flags within that proposal family. The adapter appends at most one idea after two consecutive misses. Keep the Discovery ledger frozen. Performance plans use paper evidence only because training-quality changes do not establish systems performance.

The [tests](../../tests/test_autoresearch_utility_ranking.py) exercise credit assignment, exposure exclusions, snapshot boundaries, exploration and additive planning. Run `python -m scripts.utility_scorecard` from the repository root for the measured comparison.
