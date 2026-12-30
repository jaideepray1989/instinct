# Does a second author benefit from comparing two papers?

[Study plan](PLAN.md) · [Agent](../../evidence_blocks/contrast.py) · [Integration](../../../../docs/ranked-memory.md#compare-two-papers-after-the-fourth-edit)

**The independent author had the best mean validation score.** Max with the second independent author scored 0.893863, original Max 0.893826 and Max with the two-paper comparison 0.893822. Memory trailed its matched control by 0.000041 NDCG@10. It tied ten task means and lost the other four.

The [previous study](../authored_ranked/README.md) found that requiring one catalogue pair at opening gave each task the same mechanism on every draw. Here, the author sees the first four results and the two untrained final plans. The memory path asks for two contrasting mechanisms with direct paper support. Nine of the 14 tasks received different pairs across draws. The number of distinct mechanisms implemented rose from 14 to 25. The wider search changed which ideas reached the author, but did not improve scores over Max.

**The policy failed the predeclared requirements for fresh testing.** Only four task means changed against the matched author. The minimum was nine. The differences were negative in both families and all three draws. Omitting any one task left the primary difference between −0.000044 and −0.000028. These are development results on familiar tasks where the public validation scores also select the best model. No private panels were reopened and there is no statistical significance claim.

## What happened in the sixth slot?

Both arms could keep the exact same independent Max choice. The reviewers selected an additional proposal ten times without memory and seven times with memory. Both saw a fixed fifth plan, the untested sixth choice and eligible standalone and residual variants of one extra operator. One independent proposal failed plan relevance in both forms. The remaining 83 supplied both forms. All 84 proposed operators passed manual source safety review for the CPU protocol. Some create CPU tensors and would need changes for GPU use.

| Compared with keeping the original Max proposal | Better | Unchanged | Worse |
| --- | ---: | ---: | ---: |
| Second independent author | 4 | 38 | 0 |
| Second author with memory | 1 | 40 | 1 |

* **Organic Click, draw one.** The memory author gated each event using both event features and a session profile. Relative to the first-five winner, it lost 0.000964 on one seed and gained 0.002064 on the other. Its retained mean exceeded original Max by 0.000454. The independent author gained another 0.000447 over memory.
* **Intent Blend, draw three.** The memory author predicted the group first and then conditioned slot prediction on the group. It lost 0.024396 and 0.021254 against the first-five leader. That earlier model stayed selected. Passing up the original Max proposal cost 0.000603 in retained score.
* **Compatibility and Substitutes.** Independent changes raised the task averages by 0.000160 and 0.000047 respectively. Memory left both at the original Max scores. No selected memory challenger beat the first-five winner on both seeds.

A perfect retrospective veto could choose the better retained score between K and original Max for each of the 42 pairs. This raises K to 0.893836, still 0.000026 below the actual independent author. This calculation uses only the chosen paths. The untrained options have unknown quality. An improved veto alone cannot close this particular gap.

## Measurement

We used all 14 official DNN and GR Hard Discovery tasks. Each has three archived paired Max proposals and fresh decisions for the additional author. The common Max proposal was already chosen before either final experiment had been measured in the earlier study. Each author sees its source and hypothesis without its outcome. Recall and reflection occur only in the memory arm. Separate GPT-6.3 Astra Max contexts performed each stage by draw. Reviewers ranked anonymous proposals. Coding style could reveal origin. Training and authoring opportunities match, while context, reading cost and developer effort differ.

There are 84 sessions of six edits each. We locked the new decisions before fitting and verified the original first five edits. The 67 unchanged sixth choices reuse their previous public measurements. The 17 new programs required 34 additional validation fits. All completed. Only five of the 42 paired sessions retained different programs between the two arms. After averaging the three draws within task, each of the 14 tasks has equal weight.

## Public validation NDCG@10

Higher is better. Original Max keeps its sixth plan. The other columns give a second author one chance to propose a different operator, then rank its eligible variants against the original. The primary difference compares the two second authors. Each family and the overall row count task means. Draw rows count individual task pairs. Differences within 10⁻¹² count as ties.

| Group | Original Max | Second independent author | Second author with memory | Memory − independent | Memory − original | W / T / L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL | 0.893826 | 0.893863 | 0.893822 | -0.000041 | -0.000004 | 0 / 10 / 4 |
| DNN | 0.907695 | 0.907724 | 0.907695 | -0.000030 | +0.000000 | 0 / 5 / 2 |
| GR | 0.879956 | 0.880001 | 0.879949 | -0.000052 | -0.000007 | 0 / 5 / 2 |
| Draw 1 | 0.893756 | 0.893855 | 0.893789 | -0.000066 | +0.000032 | 0 / 12 / 2 |
| Draw 2 | 0.893888 | 0.893890 | 0.893888 | -0.000002 | +0.000000 | 0 / 13 / 1 |
| Draw 3 | 0.893833 | 0.893843 | 0.893789 | -0.000053 | -0.000043 | 0 / 12 / 2 |

### Task means

Each task has three paired draws. Wins, ties and losses in this table count those three draws.

| Group | Original Max | Second independent author | Second author with memory | Memory − independent | Memory − original | W / T / L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN · Catalog Center | 0.781451 | 0.781451 | 0.781451 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| DNN · Compatibility | 0.974469 | 0.974629 | 0.974469 | -0.000160 | +0.000000 | 0 / 2 / 1 |
| DNN · Distinctiveness | 0.937656 | 0.937656 | 0.937656 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| DNN · Scarcity | 0.811037 | 0.811037 | 0.811037 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| DNN · Specialist | 0.956164 | 0.956164 | 0.956164 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| DNN · Substitutes | 0.960842 | 0.960889 | 0.960842 | -0.000047 | +0.000000 | 0 / 2 / 1 |
| DNN · Veto | 0.932245 | 0.932245 | 0.932245 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| GR · Comeback | 0.879950 | 0.879950 | 0.879950 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| GR · Coupled Signals | 0.866634 | 0.866634 | 0.866634 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| GR · Follow Through | 0.865961 | 0.865961 | 0.865961 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| GR · Intent Blend | 0.862363 | 0.862363 | 0.862162 | -0.000201 | -0.000201 | 0 / 2 / 1 |
| GR · Organic Click | 0.885985 | 0.886297 | 0.886136 | -0.000161 | +0.000151 | 0 / 1 / 2 |
| GR · Price Fit | 0.894906 | 0.894906 | 0.894906 | +0.000000 | +0.000000 | 0 / 3 / 0 |
| GR · Return Window | 0.903894 | 0.903894 | 0.903894 | +0.000000 | +0.000000 | 0 / 3 / 0 |

### Where a proposed change helped

| Researcher | Authored | Eligible | Direct | Residual | Won | Both seeds improved | Beat original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent · ALL | 42 | 41 | 10 | 0 | 4 | 1 | 4 |
| Independent · DNN | 21 | 20 | 5 | 0 | 2 | 0 | 2 |
| Independent · GR | 21 | 21 | 5 | 0 | 2 | 1 | 2 |
| Memory · ALL | 42 | 42 | 6 | 1 | 1 | 0 | 1 |
| Memory · DNN | 21 | 21 | 3 | 1 | 0 | 0 | 0 |
| Memory · GR | 21 | 21 | 3 | 0 | 1 | 0 | 1 |

Eligible means at least one version passed the checks. Direct and residual count the versions picked for training. The last three counts cover new challengers only. A win means that the sixth edit became the validation winner. The two-seed check compares that sixth proposal with the best model through edit five on both seeds. Beating the original requires a higher retained validation score than the original Max workflow after six edits.

### How much evidence reached the code?

| Stage | Occurrences | Distinct records | Distinct papers |
| --- | ---: | ---: | ---: |
| Reflected | 84 | 37 | 34 |
| Implemented | 42 | 25 | 24 |
| Trained | 7 | 6 | 6 |

The expanded library contains 700 records. The authoring policy permits the 610 paper-based ones, split into 223 DNN and 387 GR records. The query asks for two different papers. The [evidence ledger](evidence.csv) includes both operations, publication links and locators, the reflected comparison and the suggested check. A source supports the operation. The task-specific adaptation is an experiment.

## Audit the results

The original plans came from the [independent authoring run](../authored_ranked/README.md). The [common proposal](backup.csv) is that researcher’s exact choice before the final pair trained. N denotes the second independent author and K denotes the second author using two papers. The [decisions](decisions.csv) include approvals, proposal risks and reviewer reasons. In the [attempt ledger](attempts.csv) edit zero is the supplied incumbent. Only edits one through six count against the budget.

[Paired scores](paired.csv) · [Task means](tasks.csv) · [Architecture means](families.csv) · [Draws](draws.csv) · [Proposal counts](flow.csv) · [Omit one task](omit.csv)

Run the standard-library verification from the repository root. It checks the source records, the exact original Max program, public seed scores, eligibility, decisions and sensitivity calculations. It uses recorded measurements.

```bash
python -m examples.researchers.results.contrast_ranked.verify
```
