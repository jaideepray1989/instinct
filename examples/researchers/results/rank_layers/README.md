# Does a different ranking layer improve the final experiment?

**Keep the original expanded ranker.** On public validation, the new layers scored 0.8943059 NDCG@10. They gained 0.0004611 over matched Astra Max and lost 0.0001703 against the existing expanded ranker. Removing GR Intent Blend changed the gain over Max to −0.0000398. The new layers missed the [development criteria](PLAN.md). These results do not establish a statistically significant improvement.

This is a public analysis of familiar tasks. It leaves the [previous private result](../replication/README.md) unchanged. Public NDCG@10 and private Instinct points have different units.

[Run the optional agent](../../../../docs/ranked-memory.md#compare-ranking-layers) · [Implementation](../../rank_layers/) · [Task results](tasks.csv) · [All sixth options](options.csv)

[How much could a better vote recover?](OPPORTUNITY.md) includes task-level bounds and a calculator for planning an independent comparison.

## What limited the result?

Even with hindsight, choosing the best alternative for the new layers on every menu would have scored **0.8943541**. That falls below the original expanded ranker's actual score of **0.8944762**. Improving the final vote alone could not have closed the gap in this comparison.

| Family | Workflow | Actual vote | Uniform choice | Best in hindsight | Missed by vote |
| --- | --- | ---: | ---: | ---: | ---: |
| ALL | Matched Max | 0.8938449 | 0.8938484 | 0.8940337 | 0.0001888 |
| ALL | Expanded ranked | 0.8944762 | 0.8940049 | 0.8945175 | 0.0000412 |
| ALL | New layers | 0.8943059 | 0.8939526 | 0.8943541 | 0.0000482 |
| DNN | Matched Max | 0.9076663 | 0.9077276 | 0.9078801 | 0.0002139 |
| DNN | Expanded ranked | 0.9077290 | 0.9076666 | 0.9077686 | 0.0000395 |
| DNN | New layers | 0.9076572 | 0.9076516 | 0.9077235 | 0.0000664 |
| GR | Matched Max | 0.8800234 | 0.8799693 | 0.8801872 | 0.0001638 |
| GR | Expanded ranked | 0.8812234 | 0.8803432 | 0.8812664 | 0.0000430 |
| GR | New layers | 0.8809547 | 0.8802536 | 0.8809847 | 0.0000300 |

The table shows the best eligible model after six experiments. The supplied incumbent also remains eligible. Uniform choice averages over the available sixth options, including the original backup. The last column is the gap between the best possible retained score on each menu and the actual retained score.

- **N, matched Max.** The independent author proposed 84 distinct programs. Two residuals failed the original relevance screen. The reviewers replaced the backup 32 times. Five replacements won validation.
- **X, expanded ranked.** The original 28 programs appeared across the three draws. Reviewers replaced the backup 38 times. Fourteen replacements won validation.
- **L, new layers.** The agent offered 28 different programs across the same draws. Reviewers replaced the backup 34 times. Nine replacements won validation. L trailed X on all three draws by 0.000142, 0.000182 and 0.000188.

More distinct programs did not guarantee higher scores. The independent author had the strongest DNN menu in hindsight. On GR, the original expanded ranker had the highest average even with uniform choice. The three workflows differ in their implementation constraints and review decisions. These observations cannot identify a causal effect of the size of the knowledge base.

## Compare implementations with the attachment held fixed

| Family | Workflow | Direct alone | Residual alone | Retained direct | Retained residual | Retained average |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ALL | Matched Max | 0.8900147 | 0.8901211 | 0.8939188 | 0.8938384 | 0.8938786 |
| ALL | Expanded ranked | 0.8922601 | 0.8898676 | 0.8944456 | 0.8937810 | 0.8941133 |
| ALL | New layers | 0.8921992 | 0.8895053 | 0.8943090 | 0.8937607 | 0.8940349 |
| DNN | Matched Max | 0.9048365 | 0.9056624 | 0.9077670 | 0.9077856 | 0.9077763 |
| DNN | Expanded ranked | 0.9038616 | 0.9059217 | 0.9076679 | 0.9077019 | 0.9076849 |
| DNN | New layers | 0.9042326 | 0.9061128 | 0.9076634 | 0.9076613 | 0.9076623 |
| GR | Matched Max | 0.8751929 | 0.8745798 | 0.8800706 | 0.8798912 | 0.8799809 |
| GR | Expanded ranked | 0.8806586 | 0.8738135 | 0.8812234 | 0.8798601 | 0.8805418 |
| GR | New layers | 0.8801659 | 0.8728979 | 0.8809547 | 0.8798601 | 0.8804074 |

The first two measurements are the scores of the sixth models themselves. The next two include validation selection against the first five edits and incumbent. The final column weights the two attachment decisions equally. A missing attachment uses the original backup under the fixed rule. Each path trains only one sixth option.

On DNN, the [SoftSort](https://arxiv.org/abs/2006.16038) calibration improved the average raw direct and residual scores over X. Neither improvement survived validation selection. On Scarcity, for example, the direct model rose from 0.7912334 to 0.7946572. Both fell short of the 0.8110371 incumbent. X's residual cleared that score at 0.8115818, whereas L's residual reached 0.8098448.

On GR, the [RepeatNet](https://arxiv.org/abs/1812.02646) adaptation reserved discovery probability for items outside the copy mechanism's support. It improved the direct Organic Click model from 0.8829229 to 0.8858039. On Intent Blend it reduced the score from 0.8712704 to 0.8690938. The same direct options won the votes in all three draws for these comparisons. These examples illustrate behavior on the public split only.

## Task results

| Task | N | X | L | L − N | L − X |
| --- | ---: | ---: | ---: | ---: | ---: |
| DNN catalog-center | 0.7799665 | 0.7799665 | 0.7799665 | 0 | 0 |
| DNN compatibility | 0.9755898 | 0.9755898 | 0.9755898 | 0 | 0 |
| DNN distinctiveness | 0.9378015 | 0.9380066 | 0.9380484 | +0.0002468 | +0.0000418 |
| DNN scarcity | 0.8112680 | 0.8115818 | 0.8110371 | -0.0002309 | -0.0005447 |
| DNN specialist | 0.9560696 | 0.9560696 | 0.9560696 | 0 | 0 |
| DNN substitutes | 0.9608424 | 0.9608424 | 0.9608424 | 0 | 0 |
| DNN veto | 0.9321261 | 0.9320463 | 0.9320463 | -0.0000798 | 0 |
| GR comeback | 0.8796024 | 0.8796024 | 0.8796024 | 0 | 0 |
| GR coupled-signals | 0.8668366 | 0.8665623 | 0.8664754 | -0.0003612 | -0.0000869 |
| GR follow-through | 0.8665622 | 0.8663361 | 0.8665105 | -0.0000517 | +0.0001745 |
| GR intent-blend | 0.8621212 | 0.8712704 | 0.8690938 | +0.0069726 | -0.0021766 |
| GR organic-click | 0.8858449 | 0.8852897 | 0.8858039 | -0.0000410 | +0.0005143 |
| GR price-fit | 0.8948211 | 0.8948211 | 0.8948211 | 0 | 0 |
| GR return-window | 0.9043756 | 0.9046822 | 0.9043756 | 0 | -0.0003066 |

L beat N on two task means, tied seven and lost five. It beat X on three, tied seven and lost four. Omitting one task at a time gave mean differences from −0.0000398 to +0.0005243 against N and from −0.0002230 to −0.0000160 against X. All differences use unrounded scores.

## How to reproduce the arithmetic

Run `python examples/researchers/results/rank_layers/verify.py` in the checkout. It uses only the Python standard library. The [option receipts](options.csv) contain both validation fits, the common history and program identifiers, the vote, the winning edit and the lock digest. Edit 0 identifies the incumbent. The verifier reconstructs the [126 decisions](histories.csv), [workflow means](summary.csv), [14 task means](tasks.csv) and [paired comparisons](comparisons.csv).

We fixed the development plan in commit `88fdfa6` and the optional agent in `b714c69`. N and X use the three original Astra Max draws, decisions and public fits from the paired replication. L uses the same opening plans, plan-aware recall, reflections and five common experiments. The two layer references are fixed engineering choices checked against the 700-record catalogue. They consume no extra recall slots and cannot bypass approval of the original paper. New GPT-6.3 Astra Max contexts separately adapted the proposals, screened both attachments and voted on anonymous choices for each draw. The vote used only the first four validation results and the fixed fifth draft.

We checked every menu and sealed every decision before measuring the remaining options. The 376 public six-edit paths used 173 distinct task and sixth-program combinations, including 58 measured previously and 115 newly evaluated on both public validation seeds. No fits failed. Each extra path is a diagnostic fork. The agent has no access to unchosen scores. No private inputs or new private evaluations were involved.
