# Does evidence help when both researchers get the same code?

**No gain was observed in this comparison.** With identical access to 24 operators per family, Astra Max averaged 0.893837 NDCG@10 without supplied evidence and 0.893729 with plan-aware reflection. The difference was −0.000108. Eleven task means tied and three favored the independent author. The [advance criteria](PLAN.md) failed. The [agent](../../evidence_blocks/matched.py) stays opt-in.

[Usage](../../../../docs/ranked-memory.md#isolate-the-effect-of-supplied-evidence) · [Choices](choices.csv) · [Validation runs](runs.csv) · [All 42 pairs](pairs.csv) · [Task means](tasks.csv) · [Group means](groups.csv) · [Leave-one-out differences](omit.csv)

## What was held constant?

The [expanded-library comparison](../expanded_ranked/README.md) assigned a curated template to the memory researcher. Its matched independent researcher wrote a challenger from scratch. That measured a whole workflow. Here both authors saw the same implementation choices. Both received the same four observations and untrained final pair. Only K received the plan-aware reflection, the retained source records and the mapping to their paper anchors. All 24 options were available in every case for both researchers. The comparison tests how supplying evidence influences code selection from this library. Writing new code is outside its scope.

| Public validation NDCG@10 | All 14 | DNN | GR |
| --- | ---: | ---: | ---: |
| U · Max with the shared catalogue | 0.89383709 | 0.90784790 | 0.87982629 |
| K · Same catalogue plus expanded reflection | 0.89372891 | 0.90763164 | 0.87982618 |
| K minus U | −0.00010819 | −0.00021626 | −0.00000011 |
| Task wins / ties / losses for K | 0 / 11 / 3 | 0 / 5 / 2 | 0 / 6 / 1 |

The memory differences were −0.000159, −0.000159 and −0.000006 in the three draws. Leaving out any one task kept the gap negative, from −0.00011651 to −0.00000662. The near-zero retrieval difference comes entirely from one draw of Follow Through.

## Where the two paths diverged

| Stage | Pairs differing out of 42 | Tasks with any difference out of 14 |
| --- | ---: | ---: |
| Operator selected | 16 | 7 |
| Menu after relevance checks | 16 | 7 |
| Program trained in edit six | 16 | 7 |
| Final retained program | 6 | 3 |
| Retained score | 6 | 3 |

Both researchers chose a block in every case. All 116 attachment checks across the 58 distinct screen requests passed. The 26 pairs with identical menus shared the same vote and produced identical final models and seed scores. Where the menus diverged, both authors retained the same earlier model ten times. Edit six won the validation lock in 18 of 42 independent and 14 of 42 memory runs.

| Changed task mean | U | K | Difference | Draws with different finalists |
| --- | ---: | ---: | ---: | ---: |
| Catalog Center | 0.782134 | 0.780705 | −0.001429 | 2 |
| Substitutes | 0.960928 | 0.960842 | −0.000085 | 3 |
| Follow Through | 0.865882 | 0.865881 | −0.000001 | 1 |

**Catalog Center** accounts for about 94% of the net loss. Both authors suggested moving the slate center in draw one. U used a contrast between inner and outer items and compared each item’s distance with its nearest rival’s. K used a radially weighted centroid. Both ran as residuals on the measured leader. U reached 0.782273 and 0.782734 across the two validation seeds. K reached 0.779909 and 0.780812. These were the same program pairs again in draw two. Treating the draws as independent tasks would overstate the evidence.

## Why the historical result looks different

For context, the archived public validation means for N, the independent author writing an operator, and X, the original expanded-library workflow, were 0.893748 and 0.894322. K finished below both. On Intent Blend, X’s assigned two-pointer architecture scored 0.871270. Both new authors chose the same alternative on all three draws and averaged 0.862323. Changing the implementation menu, timing, attachment or author decisions can outweigh the effect of providing the literature. These historical differences do not isolate any one change.

The earlier 6.081 versus 5.273 figures use private Instinct points, a separate metric. The prespecified adjusted p-value there remains 0.129. This study used familiar public validation examples for both selection and reporting. We did not access new private panels. There is no statistical significance claim. Even a unanimous result on three nonzero task differences would have a minimum exact two-sided signed-rank p-value of 0.25. Nine changed task means were required to consider advancing.

## Procedure and limitations

We replayed three archived Astra Max plan draws and the exact opening recall and reflection from the expanded library, including 700 DNN and GR mechanism records. All four arms share the first five edits per pair. We requested **fresh adaptations, relevance checks and votes** from GPT-6.3 Astra at maximum reasoning. Six author contexts each processed 14 cases, separated by arm and draw. The adaptation used the earlier feedback and both final drafts. Only the agent could compile reviewed blocks. The authors could submit a label, target, change, contrasting example and risk.

One blinded context per draw screened the actual implementation of each attachment. Another context ranked eligible alternatives against the original sixth plan before the fifth or sixth results were released. Each context received a batch of distinct anonymized requests and was asked to treat them separately. Distinct requests for the same problem could appear together. Identical inputs within a draw used one decision. The 58 screening requests and 58 rank requests covered all 84 new paths. These decisions are correlated. Conditioning on prior prompts and programs, author sampling variation remains. The treatment also consumes more context.

We froze every decision before fitting. Twenty-three of 84 sixth slots reused prior results with identical program, protocol, task and validation seeds. The remaining 61 slots required 22 distinct two-seed measurements, since a program can recur across arms or draws. All 44 new fits finished successfully. We preserved each official six-edit history, including the baseline and incumbent as the two supplied trials. The primary result averages both validation seeds for the retained program, then three draws within each task, then all 14 task means equally. Higher is better. The tie tolerance is 10⁻¹².

## Verification

From the repository root, run the following standard-library checks.

```bash
python -m examples.researchers.results.matched_library.verify
python -m unittest tests.test_matched_researcher tests.test_matched_library_results
```

The table check matches historical trials by program, verifies which seed pairs were retained, enforces shared decisions for identical inputs and reconstructs all contrasts. The full archive includes the reviewer packets, votes, source text and recorded measurements for a separate replay of all six edits.
