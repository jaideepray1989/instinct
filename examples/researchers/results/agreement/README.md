# Which sixth experiments did Max overlook?

**The new ranking rule lowered scores for both authors.** On the 14 DNN and generative retrieval (GR) tasks, Max with a second independent author scored 0.893849 and Max with two-paper memory scored 0.893782. The paired difference was −0.000068 validation NDCG@10. Memory won one task mean, tied seven and lost six. The rule remains an opt-in diagnostic.

[Plan](PLAN.md) · [Earlier two-paper study](../contrast_ranked/README.md) · [Implementation](../../evidence_blocks/agreement.py) · [Usage](../../../../docs/ranked-memory.md#check-training-gradient-agreement)

## What a better ranker could achieve

The original Max choice was available in both arms. Each additional author could supply a standalone model and a correction to the measured leader. We measured every eligible choice on a separate path with the same five prior experiments. The hindsight columns show the highest retained score available on each menu after seeing its outcomes. A live researcher cannot see those scores when choosing.

| Group | Original Max | Independent vote | Memory vote | Independent rule | Memory rule | Independent hindsight | Memory hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 14 | 0.893826 | 0.893863 | 0.893822 | 0.893849 | 0.893782 | 0.894237 | 0.894049 |
| DNN | 0.907695 | 0.907724 | 0.907695 | 0.907724 | 0.907674 | 0.908244 | 0.907938 |
| GR | 0.879956 | 0.880001 | 0.879949 | 0.879975 | 0.879889 | 0.880231 | 0.880160 |

The best available memory choices beat the **actual** independent vote by 0.000186 on average. Giving both arms hindsight reverses this advantage. The independent options then lead by 0.000189, with ten task wins, one tie and three losses. An improved ranker could recover missed gains, but the memory proposals also have room to improve.

| Author | Menus | Better than keeping Max available | Original vote found an improvement | New rule found an improvement |
| --- | ---: | ---: | ---: | ---: |
| Independent · DNN | 21 | 10 | 2 | 2 |
| Independent · GR | 21 | 13 | 2 | 2 |
| Two papers · DNN | 21 | 6 | 0 | 0 |
| Two papers · GR | 21 | 8 | 1 | 1 |

The original reviewer missed a mean 0.000375 relative to the best independent choices and 0.000227 for memory. The smaller missed gain for memory offsets much of its weaker average menu. A score difference within 10⁻¹² counts as a tie. This includes a one-bit floating-point difference on Compatibility.

## A false positive on Catalog Center

In draw one, the memory author proposed learning which neighbor ranks matter by sorting distances and projected displacements independently. The proposal could stand alone or correct the measured leader. The original reviewer chose Max. The new rule preferred the standalone model because it won both initialization checks on two seeds. The residual, ranked second, won neither joint check on any seed. It beat Max on **both validation seeds** after training.

| Option | Original rank | Supporting initializations | Validation seed 1 | Validation seed 2 | Retained score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Max | 1 | Reference | 0.781806 | 0.781496 | 0.781651 |
| Residual | 2 | 0 of 3 | 0.784270 | 0.782001 | 0.783135 |
| Standalone | 3 | 2 of 3 | 0.781934 | 0.780490 | 0.781212 |

A zero-start residual initially reproduces its parent. Its ability to learn useful corrections may become visible only after training. Gradient directions can agree across batches even when a proposal learns the wrong ordering.

The memory rule helped on Return Window in draw one (+0.000916), but it displaced a successful Max proposal on Organic Click in draw two (−0.001716). In that draw, the first-five winner limited the loss. Across seven changed memory decisions, one helped, three tied and three hurt. Across two independent changes, one helped and one hurt.

## Scope and decision rule

This audit reuses three paired Astra Max draws on all 14 familiar problems. N denotes the independent author and K the author informed by two papers. The training diagnostic uses targets from the public training split, which adds information beyond the original unlabeled checks. Only the host sees those targets. Both arms receive the same rule and budgets. Each score is the average of the three retained two-seed means within each task, followed by the equal-weight task average.

At each of three fixed initializations, compare a candidate with the original top vote on training NDCG@10 and mean pairwise cosine of cross-entropy gradients from four disjoint batches. A candidate needs higher values on both measures and positive alignment on at least two of the same three initializations. Choose the earliest qualifying alternative in the original order. The diagnostic takes no optimizer steps. We already knew the previous reviewer outcomes. We froze the rule and its 84 decisions before measuring the unselected proposals.

Of 84 menus, 83 have three options and one has only Max. There were 250 paths, with 101 option occurrences supplied by the existing public record. The 149 unselected new programs required 298 additional validation fits, with no timeouts. The audit costs more than a live run. Each separate path keeps the first five experiments and tries one sixth. No menu outcomes reach the decision callback.

**The policy failed its advancement rule.** The memory score fell below original Max, the previous memory vote, the previous independent vote and the matched rule. Only seven task means changed against the matched rule. Leaving out any one task kept the gap negative, between −0.000097 and −0.000028. The public scores choose the winning model. They do not establish statistical significance or transfer to new tasks. No private evaluation was repeated.

## Reproduce the tables

Run this standard-library check from the repository root.

```bash
python -m examples.researchers.results.agreement.verify
```

The check joins each proposal to the [original decisions](../contrast_ranked/decisions.csv), reconstructs the promotion rule from 747 initialization records, checks paired validation seeds and rebuilds the results. The offline bundle also contains all exact programs, review packets, public measurements and the end-to-end replay.

[Options](options.csv) · [Training diagnostics](profiles.csv) · [Menus](menus.csv) · [Paired runs](pairs.csv) · [Task means](tasks.csv) · [Group means](groups.csv) · [Draws](draws.csv) · [One-task omissions](omit.csv)
