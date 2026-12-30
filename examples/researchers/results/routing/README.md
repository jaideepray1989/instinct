# Can joint training preserve Max’s best plan?

**The independent researcher with a fixed 50/50 mix had the highest mean, 0.894011.** The primary comparison favored the independent author with the same adaptive gate over the author using the expanded library. The memory arm lost 0.000197 NDCG@10 and won one task, tied six and lost seven. The [advance criteria](PLAN.md) failed. The new [researcher](../../evidence_blocks/routing.py) remains optional.

[Implementation guide](../../../../docs/ranked-memory.md#train-the-original-plan-alongside-a-challenger) · [Previous vote](../contrast_ranked/README.md) · [Component audit](../agreement/README.md) · [Task means](tasks.csv)

## Matched comparison

Higher public validation NDCG@10 is better. Each row uses all 14 DNN and generative retrieval (GR) tasks. We average the two seed scores for the retained model, then the three archived Astra Max proposal draws per task, then task means with equal weight. Differences use full precision. This study uses familiar public problems and the same validation measurements to select the winning models. It cannot establish statistical significance. The earlier private Instinct scores use a different metric.

| Workflow | DNN | GR | Overall |
| --- | ---: | ---: | ---: |
| Original Max | 0.907695 | 0.879956 | 0.893826 |
| Independent second author, vote | 0.907724 | 0.880001 | 0.893863 |
| Two-paper author, vote | 0.907695 | 0.879949 | 0.893822 |
| Independent, fixed mixture | 0.907937 | 0.880084 | 0.894011 |
| Two papers, fixed mixture | 0.907867 | 0.879899 | 0.893883 |
| Independent, adaptive gate | 0.908036 | 0.879940 | 0.893988 |
| Two papers, adaptive gate | 0.907716 | 0.879865 | 0.893790 |

The adaptive memory gap was −0.000320 for DNN and −0.000074 for GR. It was +0.000009, −0.000364 and −0.000236 across the three draws. Removing any one problem kept the difference negative, between −0.000222 and −0.000050. Catalog Center contributed the largest loss. With fixed weights the memory gap was −0.000127. The fixed memory model improved on original Max by 0.000058, with two wins, six ties and six losses. A gain over original Max can come from joint training even without memory.

## What the gate learned

We reused the public [two-paper study](../contrast_ranked/PLAN.md) decisions through the anonymous review. After four measured experiments, a second author proposed a standalone architecture and a residual on the leader. In the memory arm K, the agent used plan-aware recall and reflection to compare two paper-backed mechanisms, adapted one and screened its implementations. The independent author N used the same slots with no retrieved records. Both authors saw the same two untrained final plans. No new language-model draws were made.

The fifth experiment stayed fixed. In the sixth, we trained Max’s original plan and the highest-ranked eligible alternative together. Each variant trained with one loss and 80 updates. Adaptive and fixed both start at 50/50. Fixed keeps equal weights. Adaptive can change the weights for each example. This keeps the architecture of the original plan but its predictions can change as the two components train jointly.

The adaptive memory gates gave the extra branch **60.7%** average weight, compared with **49.5%** for the independent branch. We measured these weights on the first 256 public training inputs after fitting. In 27 combinations the gate initially had zero gradient. In all 54 of those seed fits the final weight varied across examples, with standard deviation greater than 0.000001. The gate learned to change its weights. This offers no guarantee it chose the better expert. With memory, learning the gate reduced the score by 0.000093 compared with the fixed mixture.

## Did joint training beat both components?

For this separate diagnostic, compare each joint path against the better retained score after testing either component individually in the [earlier audit](../agreement/options.csv). All three paths share the same first five edits. The better of the two reference outcomes requires hindsight. It is unavailable to the researcher. Ties use a tolerance of 10⁻¹². The last column counts combinations that beat both individual sixth programs on each raw seed and also won the validation lock.

| Author and mixing rule | Joint paths | Above both | Tied best | Below best | Won on both seeds and selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent, fixed | 41 | 7 | 20 | 14 | 6 |
| Independent, adaptive | 41 | 5 | 24 | 12 | 2 |
| Two papers, fixed | 42 | 4 | 25 | 13 | 3 |
| Two papers, adaptive | 42 | 3 | 25 | 14 | 2 |

**Scarcity, draw 3.** The memory author used a relation network to compare each candidate with nearby substitutes. Max’s plan and a residual using this proposal each retained the incumbent at 0.811037 when tested separately. Their fixed combination reached 0.812817. The adaptive combination improved to 0.811248. The gate gave about 64% of the weight to the residual. Equal weighting worked better.

**Catalog Center, draw 2.** Max scored 0.781263. A standalone proposal that sorted neighbor distances reached 0.773192 before fallback. The review ranked it ahead of the residual version. Joint training scored 0.778885 with the gate and 0.779563 with equal weights. The two models learned different weightings, but neither recovered Max’s score. A system that really protects the original proposal would have to allocate a separate trial to it or give up another experiment.

## Budget and verification

The four new paths for each of 42 task and draw pairs account for 168 six-edit sessions. We froze the choices in advance and reused the first five edits. Veto in the third independent draw lacked an eligible partner, so both modes reused the original Max choice. The 166 distinct mixtures required 332 new CPU fits and had no timeouts. Total new fit times were about 90 CPU seconds for independent proposals and 116 for memory. Counting edits equally does not ensure equal model size, reading cost or execution cost. The original component fits are separate research expenses. We did not use them for routing decisions or reopen any private evaluations.

From the repository root, run the standard-library checks below. The first reconstructs the score tables, matches all decisions to the earlier menus, verifies the retained seeds and applies the advancement rule. The second verifies the post-fit summaries and recomputes the component comparisons. Source identity and full decision replay require the accompanying archive.

```bash
python -m examples.researchers.results.routing.verify
python -m examples.researchers.results.routing.components
```

[Decisions and fits](outcomes.csv) · [Gate measurements](gates.csv) · [All pairs](pairs.csv) · [Task means](tasks.csv) · [Groups](groups.csv) · [Omissions](omit.csv)
