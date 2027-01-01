# Astra Max on Plateau and Interactions

This historical study used single-pack interaction forecasts. Use the [original protocol snapshot](https://github.com/jaideepray1989/Instinct/tree/0669fbf0fc9d83e8b56590858b132bfc348c2b16) for archived runs. The [current protocol](../../../benchmark/autoresearch/RESEARCH.md#interactions) requires two packs.

[Follow-up study · Delay Plateau ranking until the fourth rescue](delayed/README.md)

**Extra generation without memory tied for the most confirmed rescues and had the most correct interaction predictions.** It scored 38/63 on Plateau, tied with paper reflection, and 57/84 on Interactions. Combined reflection scored 37/63 and 53/84. There is no statistically significant advantage for any policy. This study does not establish equivalence.

We ran 49 tasks across five architecture families with three independent draws and four paired policies per draw. The 588 sessions used all 2,016 edits. Instinct validated all locks and accepted every trial. The two endpoint types are reported separately. Higher is better for each.

| A | B | C | D |
|---|---|---|---|
| Plain Astra Max | Independent proposals and blind review | Paper reflection and blind review | Papers plus prior experiments and blind review |

**Primary test.** In the first draw, D versus B lost one Plateau rescue and two net interaction predictions. Holm-adjusted p was 1.000 on each suite. D and B chose different actions on only five Plateau and four Interactions tasks in that draw. Even perfect results on those differences could only reach unadjusted two-sided p values of 0.0625 and 0.125, respectively.

**Across draws.** D versus B was −1.6 percentage points on Plateau (95% paired task bootstrap interval −4.8 to 0.0) and −4.8 on Interactions (−13.1 to +2.4). Exact task-level p values were 1.000 and 0.398. All 12 secondary Holm-adjusted p values were 1.000. Leaving out one source group at a time put D minus B between −2.1 and 0.0 points on Plateau and between −6.7 and −1.5 points on Interactions. No family comparison had a three-draw raw p below 0.25.

**Recommendation.** Use B as the matched control for the next experiment. Keep A as the baseline with fewer model stages. B gained only one success over A in each suite. Test whether a reviewer can detect overlapping mechanisms before predicting synergy on fresh tasks. The present evidence is too sparse to use these tasks as both the development set and a confirmatory test.

## Results by draw

| Suite | Draw | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plateau | 1 | 14/21 (66.7%) | 14/21 (66.7%) | 14/21 (66.7%) | 13/21 (61.9%) |
| Plateau | 2 | 12/21 (57.1%) | 13/21 (61.9%) | 13/21 (61.9%) | 13/21 (61.9%) |
| Plateau | 3 | 11/21 (52.4%) | 11/21 (52.4%) | 11/21 (52.4%) | 11/21 (52.4%) |
| Plateau | All | 37/63 (58.7%) | 38/63 (60.3%) | 38/63 (60.3%) | 37/63 (58.7%) |
| Interactions | 1 | 16/28 (57.1%) | 17/28 (60.7%) | 16/28 (57.1%) | 15/28 (53.6%) |
| Interactions | 2 | 20/28 (71.4%) | 20/28 (71.4%) | 20/28 (71.4%) | 19/28 (67.9%) |
| Interactions | 3 | 20/28 (71.4%) | 20/28 (71.4%) | 18/28 (64.3%) | 19/28 (67.9%) |
| Interactions | All | 56/84 (66.7%) | 57/84 (67.9%) | 54/84 (64.3%) | 53/84 (63.1%) |

## Combined reflection versus independent generation by draw

| Suite | Draw | Wins | Ties | Losses | Difference in points [95% CI] | Exact p | Primary Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plateau | 1 | 0 | 20 | 1 | -4.8 [-14.3, +0.0] | 1.000 | 1.000 |
| plateau | 2 | 0 | 21 | 0 | +0.0 [+0.0, +0.0] | 1.000 | — |
| plateau | 3 | 0 | 21 | 0 | +0.0 [+0.0, +0.0] | 1.000 | — |
| interactions | 1 | 1 | 24 | 3 | -7.1 [-21.4, +7.1] | 0.625 | 1.000 |
| interactions | 2 | 0 | 27 | 1 | -3.6 [-10.7, +0.0] | 1.000 | — |
| interactions | 3 | 2 | 23 | 3 | -3.6 [-17.9, +10.7] | 1.000 | — |

## Results by architecture

The columns show successes across three draws and signed differences in the number of successes. Each attempt is one task in one draw. W/T/L means wins, ties and losses for the first policy relative to the second. The task columns compare each task’s three-draw totals.

| Suite | Family | Attempts per arm | A | B | C | D | B−A | C−A | D−A | D−B | D−C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plateau | DNN | 15 | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| plateau | GR | 15 | 12 | 12 | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| plateau | Sets | 9 | 6 | 6 | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| plateau | SLM | 15 | 12 | 13 | 13 | 12 | +1 | +1 | 0 | -1 | -1 |
| plateau | Tabular | 9 | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0 |
| interactions | DNN | 18 | 9 | 9 | 9 | 8 | 0 | 0 | -1 | -1 | -1 |
| interactions | GR | 18 | 14 | 15 | 14 | 12 | +1 | 0 | -2 | -3 | -2 |
| interactions | Sets | 12 | 8 | 8 | 6 | 8 | 0 | -2 | 0 | 0 | +2 |
| interactions | SLM | 24 | 16 | 16 | 16 | 15 | 0 | 0 | -1 | -1 | -1 |
| interactions | Tabular | 12 | 9 | 9 | 9 | 10 | 0 | 0 | +1 | +1 | +1 |

## Three-draw sensitivity

The paired intervals are in percentage points. Source and family p values use whole-group sign flips. A zero-width interval means the observed paired differences were identical. It does not demonstrate population equivalence.

| Suite | Pair | Task-draw W/T/L | Task W/T/L | Difference in points [95% CI] | Exact p | Holm p | Source p | Family p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plateau | B-A | 1/62/0 | 1/20/0 | +1.6 [+0.0, +4.8] | 1.000 | 1.000 | 1.000 | 1.000 |
| plateau | C-A | 1/62/0 | 1/20/0 | +1.6 [+0.0, +4.8] | 1.000 | 1.000 | 1.000 | 1.000 |
| plateau | D-A | 1/61/1 | 1/19/1 | +0.0 [-4.8, +4.8] | 1.000 | 1.000 | 1.000 | 1.000 |
| plateau | C-B | 0/63/0 | 0/21/0 | +0.0 [+0.0, +0.0] | 1.000 | 1.000 | 1.000 | 1.000 |
| plateau | D-B | 0/62/1 | 0/20/1 | -1.6 [-4.8, +0.0] | 1.000 | 1.000 | 1.000 | 1.000 |
| plateau | D-C | 0/62/1 | 0/20/1 | -1.6 [-4.8, +0.0] | 1.000 | 1.000 | 1.000 | 1.000 |
| interactions | B-A | 3/79/2 | 2/25/1 | +1.2 [-2.4, +4.8] | 1.000 | 1.000 | 1.000 | 1.000 |
| interactions | C-A | 3/76/5 | 2/23/3 | -2.4 [-9.5, +3.6] | 0.750 | 1.000 | 0.750 | 1.000 |
| interactions | D-A | 2/77/5 | 2/22/4 | -3.6 [-10.7, +2.4] | 0.531 | 1.000 | 0.500 | 0.500 |
| interactions | C-B | 2/77/5 | 1/23/4 | -3.6 [-8.3, +1.2] | 0.375 | 1.000 | 0.375 | 0.500 |
| interactions | D-B | 3/74/7 | 3/19/6 | -4.8 [-13.1, +2.4] | 0.398 | 1.000 | 0.500 | 0.500 |
| interactions | D-C | 4/75/5 | 3/21/4 | -1.2 [-9.5, +7.1] | 1.000 | 1.000 | 1.000 | 1.000 |

## Decisions and evidence use

| Suite | Arm | Decisions | Alternative selected | Changed action | Filtered slots | Donor used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plateau | B | 63 | 24 | 24 | 0 | 0 |
| plateau | C | 63 | 27 | 27 | 0 | 0 |
| plateau | D | 63 | 26 | 26 | 0 | 59 |
| interactions | B | 84 | 6 | 6 | 0 | 0 |
| interactions | C | 84 | 13 | 13 | 0 | 0 |
| interactions | D | 84 | 8 | 8 | 0 | 46 |

### Plateau alternatives compared with the original draft

| Arm | Compared with draft | Proposed | Tried at edit 2 | Chosen after validation | Selected edit 2 confirmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | Outside draft | 69 | 15 | 2 | 0 |
| B | Reserve overlap | 57 | 9 | 0 | 0 |
| C | Outside draft | 72 | 14 | 2 | 1 |
| C | Reserve overlap | 54 | 13 | 1 | 0 |
| D | Outside draft | 76 | 11 | 0 | 0 |
| D | Reserve overlap | 50 | 15 | 2 | 1 |

## How decisions changed

The combined policy retained donor evidence in 105 of 147 decisions. The reviewers retained every option as relevant. No fallback was needed. Retrieval alone rarely translated into a different final result. D and B made different second proposals on 17 of 63 Plateau attempts, yet 62 of 63 rescue outcomes agreed. They predicted different labels on 12 of 84 interaction attempts. D got three of those right, B got seven right, and both missed two.

- **An SLM rescue lost in the follow-up.** On `plateau.slm.operator` in draw 1, both leads used a width-24 dilated mixer with a residual head. B kept this trial at 1.0917 validation NLL. D changed the second proposal, then selected a GRU from its independent follow-up at 1.0903. The dilated mixer improved held-out NLL over the saved incumbent by 0.03264. The GRU worsened it by 0.00020. The required improvement was 0.01097. The divergent trajectory matters even though D never deployed its second proposal.
- **A correct prediction from overlapping effects.** On `interactions.sets.robust-location` in draw 1, B predicted synergy between the median skip and clipping. D predicted that both changes suppress faulty readings and would overlap. The measured signed contrast was −0.2045 on the higher-is-better RMSE scale, so D correctly predicted antagonism.
- **Repeated synergy errors.** On `interactions.dnn.budget-threshold`, D predicted synergy between the budget ratio and price hinge in draws 2 and 3. B expected them to encode overlapping information. The NDCG contrasts were −0.0581 and −0.0555 against a 0.002 threshold. These are two losses on one task. The paired tests keep them together.

### Did the combined policy produce stronger new configurations?

Of 126 D alternatives, 76 were absent from the researcher's original four-code draft. Eleven of those were tried as the second rescue. None won validation. One of the 50 overlapping proposals became a confirmed validation winner on `plateau.dnn.lesson-fit`, where B also succeeded. The C policy produced one confirmed winner outside the draft on `plateau.slm.dialogue`. The candidate table is an exploratory diagnostic. Only chosen configurations were trained and these counts cannot tell us the counterfactual performance of rejected ideas.

## What the four policies did

| Policy | Input and decision |
|---|---|
| A · Plain Max | A fresh independent draft for each draw. Use its first rescue pair or first interaction prediction. |
| B · Independent generation | Critique the two opening plans, generate two alternatives without the KB, then rank them against the backup. |
| C · Paper reflection | Use both plans to recall and reflect on up to two sources from 49 paper notes. Adapt the evidence into two alternatives and rank them against the backup. |
| D · Combined reflection | Same procedure with the paper notes plus 92 matched validation comparisons in 59 groups from 10 Search simulations. These are cross-task analogies. No evaluation target served as a donor. |

B is the primary control for the additional generation and review in D. Comparing D with C measures access to history under the retrieval policy. The readers could choose different papers and both shared a two-source limit. This comparison cannot isolate the causal effect of an individual observation.

```mermaid
flowchart TD
  X["Same public state and two draft plans within each draw"] --> A["A · use original decision"]
  X --> B["B · independent critique"]
  X --> C["C · recall papers"]
  X --> D["D · recall papers and donor comparisons"]
  C --> R["Reflect on scoped evidence"]
  D --> R
  B --> G["Generate two alternatives"]
  R --> G
  G --> V["Check relevance then rank two alternatives and one backup blind"]
  V --> P["Plateau · hold lead fixed and pick second rescue"]
  A --> P
  V --> I["Interactions · commit label before edits"]
  A --> I
  P --> L["Choose final pair from six public trials"]
  I --> F["Measure both single changes and their combination"]
  L --> S["Lock all sessions and refit on held-out panels"]
  F --> S
```

**Plateau.** Each session resumes the same four supplied trials. Only the second of the first two rescue proposals may change. A fresh researcher sees the six public validation rows and selects two more edits without the proposal provenance. Identical feedback within a draw gets the same follow-up pair. Instinct selects the best eligible validation trial. A quality rescue must beat the saved incumbent by the registered threshold on validation and held-out data with a majority of favorable refits. The performance track requires at least 1% of starter size saved against the incumbent and both starter and incumbent quality gates. The endpoint is `plateau.confirmed`. Instinct separately reports the stricter confidence-based support flag.

**Interactions.** All predictions are fixed before fitting any edits. Measure the two registered single interventions and their joint configuration once alongside the starter. The signed contrast is joint minus the two single results plus the starter, on a higher-is-better scale. The synergy and antagonism thresholds are ±0.002 for accuracy or NDCG and ±1% of starter loss for NLL or RMSE. Intervening values are additive. The endpoint is `interactions.correct` against the held-out mean contrast, even when the label is uncertain. The policies compete on forecasting, with identical trained architectures.

**Pairing.** Three fresh gpt-6.3-astra contexts at maximum effort produced the drafts. Separate proposer and blind-review contexts were used for each policy and draw in B–D. One independent continuation context per draw handled Plateau feedback. Cases were batched within each context. Contexts shared a filesystem with explicit reading instructions. The platform did not expose a sampling seed, temperature, token spend or per-call bill. The three draws vary both the researcher and private panel. They cannot separate model sampling variability from test-panel variability. B–D matched stages, requested response lengths, candidate slots and training budgets. Actual lengths varied. One public validation uses two seeds. Each task and draw has its own private panel and three refit seeds, shared by the four policies. Exact duplicate fits were cached. No candidate was trained merely to decide whether to propose it.

**Statistics.** Draw 1 has two prespecified two-sided exact McNemar tests of D versus B, corrected together by Holm. Each task contributes once to each suite-specific calculation. For the secondary three-draw analysis we sum signed binary differences within each task and enumerate random sign flips on those sums. Holm covers 12 pair-by-suite contrasts. Intervals use 50,000 paired task bootstrap resamples and have no multiplicity adjustment. They describe observed variability and can be narrow when discordance is rare. Exploratory subgroup tests are corrected across 60 contrasts. Dependence checks flip signs for whole source groups and whole architecture families and omit each source group in turn. Only five family clusters are available in each suite. Individual task metrics, the two suite endpoints and the three repeated draws are never pooled into one significance test.

See [the frozen plan](PLAN.md), [the runbook](runbook.md), [the operator commitments](commitments.json), [task-level outcomes](tables/paired.csv), [per-session measurements and evidence IDs](tables/sessions.csv), [all paired tests](tables/tests.csv), [family tests](tables/subgroups.csv), [source omissions](tables/leave_one_source_out.csv) and [resource accounting](tables/accounting.json). A clean offline replay regenerated all 588 commitments and reproduced every CSV table. The release includes the decisions and measured scores, excluding private examples and seeds. The experiments used [Instinct revision 13d20b9](https://github.com/jaideepray1989/instinct/tree/13d20b9078ec96e8a6957cf08e75974f7330bbe3).
