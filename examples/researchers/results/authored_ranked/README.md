# Writing a challenger after four experiments

**Independent Astra Max scored 0.893826 and Max with expanded ranked memory scored 0.893706.** The difference was −0.000120 validation NDCG@10. Memory won more task averages than it lost, but its losses were larger. It trailed in both architecture families and every draw. Keep the new researcher experimental.

[Protocol](PLAN.md) · [Researcher](../../evidence_blocks/authored.py) · [Integration](../../../../docs/ranked-memory.md#write-a-challenger-after-four-experiments)

This development comparison uses the 14 DNN and generative retrieval (GR) Hard Discovery tasks. Each task has three archived Astra Max draws of the independent proposals. Each arm gets six edits. The new author sees four measured edits, the validation leader and both untrained final plans. Each arm can propose one new trainable operator, offered alone or as a residual on the leader. The relevance reviewer and the final ranker see those proposals in separate contexts. The fifth experiment stays fixed. The ranker can keep the independent backup in slot six. Each arm retains its best public validation model.

**The policy failed its advancement criteria.** Ten of 14 task means differed, clearing the nine-task requirement. The policy beat the independent backup and the previous Max workflow overall. It lost to the previous memory policy by 0.000034 and to the matched Max author by 0.000120. It also missed the requirement for no family decline. There was no private follow-up. Using these public scores to select models and developing on familiar tasks precludes a claim of statistical significance on independent data.

## Why the win count and mean disagree

* **DNN Catalog Center** explains the entire net DNN loss. Max tested whether the directions from each item to its neighbors cancel. An item surrounded on all sides can beat one with an equally dense cluster to its right. This improved on both validation seeds in all three draws. Memory retained a leave-one-out prototype mechanism at opening. Its rankers chose two residuals and one backup. In draw one both arms chose residuals that won validation, but the Max residual gained 0.00153 and 0.00279 on the two seeds. Memory changed them by −0.00056 and +0.00127. Across draws, Max led by 0.002114 on this task.
* **DNN Scarcity** was memory's largest gain at +0.000780. Its two winning challengers each lost on one seed. Across both families, the two workflows each had 12 winning challengers. Only five of memory's challengers beat the first-five leader on both seeds, compared with nine for Max.
* **GR** supplied three winning challengers for memory and seven for Max. The largest GR loss was Organic Click at −0.000510. The new memory policy also fell below the previous composition policy in GR by 0.000308.

## How much of the library reached the author?

Opening recall and reflection used the expanded library with 700 mechanism records, the original evidence and the literature supplement. We replayed the exact [catalogue study](../catalogue_ranked/README.md) requests and responses. The retrieval prompt asks for the best supported pair. Every one of the 42 memory sessions supplied exactly one pair of a mechanism and an approved general paper. Each task used the same mechanism across its three draws. Their 14 distinct mechanism records cite ten sources. Three general papers served as anchors. New implementation choices could vary, but the evidence available after feedback was already fixed. This comparison measures that workflow. It cannot separate retrieval quality from the effects of prompting, code generation and ranking.

All new author, relevance and ranking decisions used separate GPT-6.3 Astra Max contexts per arm and draw. The rankers saw anonymized source, observations and behavior diagnostics. Style can reveal origin. One DNN proposal lost both variants because the implementation subtracted away a required residual. Its backup stayed in the sixth slot. The other 83 proposals supplied both variants. Every submitted source passed static and manual code safety review for the CPU protocol. Some programs construct CPU tensors and may require changes on a GPU.

The 84 sessions cover 504 edit slots. The two arms share each five-edit prefix. We matched previous public measurements by task, training protocol, source and seeds. The run made 78 distinct new two-seed validation computations, including some backup programs, with no timeouts. The supplemental replay records exact decisions and measurements. Local checksums detect changes to archived data and do not independently certify the time of a decision.

## Validation NDCG@10

Higher is better. Family rows count wins over task means. Draw rows count wins over the 14 tasks in that draw. The controls had the same training and proposal budgets. Reading and implementation costs differ.

| Group | Matched Max | Expanded memory | Change | W / T / L |
| --- | ---: | ---: | ---: | ---: |
| ALL | 0.893826 | 0.893706 | -0.000120 | 6 / 4 / 4 |
| DNN | 0.907695 | 0.907573 | -0.000121 | 4 / 2 / 1 |
| GR | 0.879956 | 0.879838 | -0.000118 | 2 / 2 / 3 |
| Draw 1 | 0.893756 | 0.893705 | -0.000051 | 3 / 9 / 2 |
| Draw 2 | 0.893888 | 0.893690 | -0.000198 | 2 / 9 / 3 |
| Draw 3 | 0.893833 | 0.893722 | -0.000110 | 4 / 6 / 4 |

### Comparison with the previous researcher and the common backup

The [previous researcher](../composed_ranked/README.md) could combine two approved proposals. The [backup control](../ranking_audit/README.md) always trains the original sixth draft. Each column below shows the score of the new memory researcher minus the indicated control. All four controls share the same first five fits on each task and draw.

| Group | New Max | Previous Max | Previous memory | Keep backup |
| --- | ---: | ---: | ---: | ---: |
| ALL | -0.000120 | +0.000106 | -0.000034 | +0.000111 |
| DNN | -0.000121 | +0.000309 | +0.000241 | +0.000187 |
| GR | -0.000118 | -0.000098 | -0.000308 | +0.000035 |

### Task means over three draws

The final column counts the three paired draws.

| Group | Matched Max | Expanded memory | Change | W / T / L |
| --- | ---: | ---: | ---: | ---: |
| DNN · Catalog Center | 0.781451 | 0.779337 | -0.002114 | 0 / 0 / 3 |
| DNN · Compatibility | 0.974469 | 0.974469 | 0.000000 | 0 / 3 / 0 |
| DNN · Distinctiveness | 0.937656 | 0.937728 | +0.000072 | 1 / 2 / 0 |
| DNN · Scarcity | 0.811037 | 0.811817 | +0.000780 | 2 / 1 / 0 |
| DNN · Specialist | 0.956164 | 0.956164 | 0.000000 | 0 / 3 / 0 |
| DNN · Substitutes | 0.960842 | 0.961201 | +0.000359 | 2 / 1 / 0 |
| DNN · Veto | 0.932245 | 0.932298 | +0.000054 | 1 / 1 / 1 |
| GR · Comeback | 0.879950 | 0.879602 | -0.000348 | 0 / 2 / 1 |
| GR · Coupled Signals | 0.866634 | 0.866634 | 0.000000 | 0 / 3 / 0 |
| GR · Follow Through | 0.865961 | 0.866073 | +0.000112 | 1 / 1 / 1 |
| GR · Intent Blend | 0.862363 | 0.862162 | -0.000201 | 0 / 2 / 1 |
| GR · Organic Click | 0.885985 | 0.885475 | -0.000510 | 1 / 0 / 2 |
| GR · Price Fit | 0.894906 | 0.895023 | +0.000117 | 1 / 2 / 0 |
| GR · Return Window | 0.903894 | 0.903894 | 0.000000 | 0 / 3 / 0 |

## From idea to winner

| Researcher | Proposed | Eligible | Trained directly | Trained as residual | Won validation | Improved both seeds | Beat backup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Max · ALL | 42 | 42 | 31 | 8 | 12 | 9 | 11 |
| Max · DNN | 21 | 21 | 15 | 5 | 5 | 4 | 4 |
| Max · GR | 21 | 21 | 16 | 3 | 7 | 5 | 7 |
| Memory · ALL | 42 | 41 | 19 | 13 | 12 | 5 | 11 |
| Memory · DNN | 21 | 20 | 8 | 11 | 9 | 4 | 8 |
| Memory · GR | 21 | 21 | 11 | 2 | 3 | 1 | 3 |

The memory authors used 14 distinct mechanism records with 3 paper anchors. The papers motivate the operators. Each adaptation is a local experiment. The matched researchers received no library evidence. They could draw on knowledge already present in the model.

The final three counts refer to the new challengers. A validation win means the sixth experiment became the selected model. A two-seed improvement requires beating the best model through edit five on each seed separately. Beating the backup requires surpassing its retained score after all six edits. The number of distinct winning challenger programs was 12 for Max and 12 for memory.

## Inspect the evidence

Each arm has 42 sessions. Edit zero in the [attempt ledger](attempts.csv) is the supplied incumbent. Edits one through six are the research budget. The [designs and votes](decisions.csv) include the proposed ranking contrast, failure mode, source, screen and reason for the final choice. N denotes Max and K denotes ranked memory. The [paired scores](paired.csv) compare the selected models. The [backup table](backup.csv) records the first-five leader's seed scores and each seed's change from training the original backup.

[Task means](tasks.csv) · [Family means](families.csv) · [Draw means](draws.csv) · [Selection counts](flow.csv)

Run the standard-library check from the repository root.

```bash
python -m examples.researchers.results.authored_ranked.verify
```

It checks the common histories, both validation seeds, retained scores, program identities, denominator and summaries. It uses the recorded measurements. It does not repeat model inference or training.
