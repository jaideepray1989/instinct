# Validation transfer with ranked memory

The transfer agent changes five DNN and five GR candidates, their ranking instructions and final selection on all 14 ranking tasks. It retains the original policy on sets, SLM and tabular. See the [implementation and use](../../../../docs/ranked-memory.md#check-whether-a-late-ranking-gain-is-stable). The original ranked policy remains available unchanged.

## Comparison

Each cell averages three paired draws within each task and seven tasks per architecture. Higher Instinct points are better. N is equally provisioned Astra Max with independently generated extra proposals. M uses the original ranked memory bank. R uses the transfer agent.

| Architecture | Matched Max (N) | Current ranked (M) | Transfer (R) | R − N | R − M |
|---|---:|---:|---:|---:|---:|
| DNN | 9.826 | 9.854 | 9.881 | +0.055 | +0.027 |
| GR | 3.103 | 3.670 | 3.787 | +0.684 | +0.118 |
| Sets | 5.845 | 5.970 | 5.970 | +0.125 | 0.000 |
| SLM | 2.999 | 16.302 | 16.302 | +13.303 | 0.000 |
| Tabular | 37.087 | 45.984 | 45.984 | +8.897 | 0.000 |
| DNN and GR | 6.465 | 6.762 | 6.834 | +0.370 | +0.072 |
| All tasks | 11.772 | 16.356 | 16.385 | +4.613 | +0.029 |

The primary comparisons used two-sided exact paired signed ranks across 35 task means, dropping zeros, with midranks and Holm correction across both tests. The mean intervals come from 100,000 paired bootstrap samples of tasks.

- Against matched Max, the change was +4.613 points (95% interval +0.610 to +10.354, adjusted p = 0.001949). Across tasks there were 23 wins, 6 ties and 6 losses.
- Against current ranked memory, the change was +0.029 points (95% interval -0.196 to +0.255, adjusted p = 0.4688). Across tasks there were 5 wins, 28 ties and 2 losses.

Only the DNN and GR results can change between R and M. The seven-task architecture comparisons are descriptive. With seven tasks, even seven nonzero changes in one direction cannot meet the first Holm threshold across ten tests.

## Candidate quality and transfer

Of 60 revised candidate variants across three draws, 36 passed the relevance screen. Nine of the 30 revised task and draw pairs retained no candidate. They kept the backup and count in full. The reviewer saw the results of the first four edits and the fixed fifth draft. It could replace only the sixth.

| Policy across DNN and GR | Edit 6 beat earlier leader | Edit 6 selected | Selected edit 6 transferred | Any selected edit transferred |
|---|---:|---:|---:|---:|
| Matched Max | 11 | 11 | 10 | 37 |
| Current ranked | 14 | 12 | 10 | 36 |
| Transfer | 14 | 13 | 10 | 34 |

Counts are out of 42 sessions per policy. The earlier leader is the best eligible model after four edits. Transfer requires an improvement over the supplied incumbent on validation and on both held-out panels without a severe regression. It is distinct from the stricter benchmark confirmation. The two-seed check changed the validation selection in 5 sessions. There is no measurement of unselected alternatives on the private panels, so the effect of the check alone is unknown.

### Where the gains came from

On the 14 target tasks, R gained 0.072 points over M (95% task bootstrap interval −0.488 to +0.637). Five tasks improved, seven tied and two declined. There is no clear evidence of a general improvement. **Keep the original bank as the starting point.**

- DNN substitutes gained 2.775 points on average. Scarcity lost 2.586 points, despite a higher public validation score than M in all three draws. The two changes nearly canceled out.
- GR gained 0.118 points on average over M. In the 15 revised GR sessions, three redesigned pointers were trained in slot six. None became the selected model. Differences in the final GR scores came from retaining independent options, keeping earlier models or applying the validation rule.
- In both memory policies, edit six beat the earlier validation leader in 14 of the 42 target sessions. Ten selected sixth edits transferred in each policy. Across all edits, 34 transfer-agent sessions improved on the incumbent on both panels, compared with 36 current-memory sessions.

See the [proposal decisions](mechanisms.csv) for the specific gap, transfer risk, paper and review for each changed menu.

## Protocol and verification

Three independent Astra Max opening draws from the earlier experiment fixed the first pair and proposal opportunities. On all 35 tasks Astra Max made fresh decisions for edits 3–6 in each draw. All policies got 37 block slots and up to 74 variants before filtering per draw. Input and token costs can differ. M and R used identical plan-aware recall and reflection. New menus got separate adaptation, screening and anonymous ranking. The remaining tasks shared identical rankings between M and R.

All 315 sessions completed six edits before scoring. Exact repeat fits were shared. Scoring used two fresh panels per draw with three paired refits per panel. The earlier studies informed development on these familiar tasks. The result does not establish generalization to new tasks.

Run the following command from the repository root with Python 3.10 or newer. It checks the 105 [paired measurements](paired.csv) and reproduces the [family means and comparisons](families.csv) without ML dependencies.

```bash
python examples/researchers/results/transfer_ranked/summarize.py
```

See [task means](tasks.csv), [draws](draws.csv), [candidate quality](quality.csv), [validation decisions](validation.csv), [tests](tests.csv) and the exploratory [current versus matched comparison](controls.csv). The validation table records the two-seed criterion for every policy. Only R uses it to select a model. Edit 0 means the supplied incumbent.
