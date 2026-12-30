# How much can a better sixth choice help?

**Ranking alone could recover at most 0.000070 NDCG@10 for expanded memory on these menus.** Even choosing after seeing all validation scores would raise the mean to 0.893810, below the earlier independent Max workflow's [0.893822](../composed_ranked/README.md). The largest opportunity for DNN is generating better alternatives. In generative retrieval (GR), the reviewer also missed some useful combinations.

This is a public validation diagnostic on the [composition study](../composed_ranked/README.md). It does not estimate performance on new tasks or the private Instinct score. Three archived proposal draws cover 14 tasks. Each task carries equal weight after averaging the three draws. No new model votes were sampled.

## What the agent could select

The original reviewer saw four edits. The fifth was fixed. It could keep the independent backup or select a previously approved alternative for the sixth slot. Both arms had that same backup. Each number below is the **best validation score retained after six edits**, including the supplied incumbent. The hindsight column uses knowledge unavailable to a live researcher.

| Family | Workflow | Keep backup | Reviewer | Calibrated | Hindsight maximum | Missed gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DNN | Independent Max | 0.907386 | 0.907264 | 0.907264 | 0.907429 | 0.000164 |
| DNN | Expanded memory | 0.907386 | 0.907333 | 0.907333 | 0.907386 | 0.000054 |
| GR | Independent Max | 0.879803 | 0.879935 | 0.879935 | 0.879980 | 0.000045 |
| GR | Expanded memory | 0.879803 | 0.880146 | 0.880146 | 0.880233 | 0.000087 |
| All | Independent Max | 0.893595 | 0.893600 | 0.893600 | 0.893704 | 0.000104 |
| All | Expanded memory | 0.893595 | 0.893739 | 0.893739 | 0.893810 | 0.000070 |

The original memory advantage of +0.000140 combines a +0.000105 difference between the two hindsight maxima and a net ranking advantage of +0.000034. The latter comes from Max missing more of its available gain. Values are rounded separately.

* In **DNN**, no memory challenger improved on keeping the independent backup in 21 opportunities. The only missed gain came from not keeping that backup on Catalog Center in draw three.
* In **GR**, at least one memory challenger beat the backup in 12 of 21 opportunities. All three Price Fit decisions and the first two Return Window decisions missed a better mixture. Follow Through in draw one missed the backup.
* Across both families, 27 of the 42 memory menus had no option that could beat the best result through edit five. In seven menus the reviewer missed a higher score. The other eight either selected a best challenger or retained a winning backup.
* The hindsight memory maximum beats the actual Max vote on six task means, ties seven and loses one. This is a particularly generous comparison because only the memory side can see the outcomes. It cannot establish statistical significance.

## A missed opportunity on Return Window

In draw two, the direct model won the reviewer vote. It used a learned attention signal to account for event recency. Its mean validation score fell below the existing best, which remained selected. The combination mixed the reviewed proposal and a previous architecture in probability space. It gained on both seeds. The backup looked promising on one seed but lost more on the other.

| Sixth choice | Seed 1 gain | Seed 2 gain | Raw mean | Retained mean |
| --- | ---: | ---: | ---: | ---: |
| Direct | −0.001164 | +0.000150 | 0.903075 | 0.903582 |
| Combination | +0.000771 | +0.000651 | 0.904293 | 0.904293 |
| Backup | +0.001375 | −0.001941 | 0.903299 | 0.903582 |

The new [rank calibration](../../evidence_blocks/calibration.py) used only the same arm's other 13 tasks. All three draws of the current problem were excluded. The fitted preference conflicted with the original vote 11 times for Max and seven times for memory. Only two alternatives per arm remained first after each donor task was removed individually. Their strongest minimum leads were 0.00106 and 0.00652 normalized units, below the fixed 0.02 threshold. **Zero of 84 decisions changed.** We kept the threshold fixed. See the [integration guide](../../../../docs/ranked-memory.md#learn-from-public-ranking-decisions).

## Additional computation and limits

The [plan](PLAN.md) and researcher were fixed before fitting the remaining options. Each replay is a separate six-edit trajectory with an identical five-edit prefix. All 245 eligible options were retained, including the two residuals in sessions that lacked an approved standalone branch. Matching task, source, protocol and seed lists reduced this to 155 distinct computations. The archives supplied 89. **66 additional programs required 132 new validation fits**. All completed. The offline cost is additional to the previous study. No session uses untried outcomes to choose its sixth option. Only the retrospective upper bound uses every outcome in a menu.

These public tasks informed development. Validation both selects and evaluates models. The hindsight calculation is limited to this particular set of candidates and scores. New architectures could change it. Related problems may share structure even when their text differs. Each arm trains its calibrator separately, using only anonymous reviewer and behavior features. The source of a program may be inferable from its behavior.

The [raw task table](tasks.csv) preserves even tiny numerical differences. The two hindsight maxima differ by 2.22 × 10⁻¹⁶ on Compatibility in favor of Max. Comparing these maxima gives four wins, six ties and four losses for memory under exact comparison. Treating differences below 10⁻¹² as ties gives four wins, seven ties and three losses. Neither convention affects the memory-versus-backup counts.

[All options](options.csv) · [Votes and missed gains](reviews.csv) · [42 paired rows](paired.csv) · [Coverage](coverage.csv) · [Family means](means.csv)

N identifies independent Max. K identifies expanded memory. The base is the best score through edit five. Run the following from the repository root for a standard-library check of the tables.

```bash
python -m examples.researchers.results.ranking_audit.verify
python -m unittest discover -s tests -p 'test_ranking_audit.py'
```

The full archive also reconstructs each lock and performs the leave-one-task-out fits from the public packets and recorded validation measurements. It requires no new model service calls.
