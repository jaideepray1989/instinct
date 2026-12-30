# Testing ranked memory beyond Hard Discovery

**Earlier design proposal.** This excerpt provides the original rationale. Only the two primary suites and four study policies were executed in this run. See [the frozen analysis plan](PLAN.md) for the actual design and [the runbook](runbook.md) for reproduction.

[Operator roster](kb/roster.csv) · [Coverage and prior results](kb/coverage.csv) · [Input digests](kb/audit.json) · [Instinct code revision](https://github.com/jaideepray1989/instinct/tree/13d20b9078ec96e8a6957cf08e75974f7330bbe3)

## Where to spend the next run

Keep the five families from the original study. Exclude vision and temporal. Use the existing 35 Discovery tasks for regression checks and 15 Search tasks for development. Report the other 120 separately. These are public task definitions with private evaluation packs. They are new to this comparison and have appeared in earlier studies.

| Suite | Tasks | Edits | Earlier Ada / Bo / Hybrid successes | Decision and endpoint |
|---|---:|---:|---|---|
| Plateau | 21 | 4 | 9 / 9 / 8 | Resume exactly the same four stalled trials. Score a confirmed improvement over the saved incumbent using `plateau.confirmed`. |
| Interactions | 28 | 3 | 18 / 11 / 18 | Predict synergy, antagonism or additivity before edits. Measure A, B and AB exactly once alongside the starter. Use `interactions.correct` on the paired test contrast. |
| Transfer | 35 | 7 | 32 / 33 / 32 | Start from the starter. Test whether a ranked proposal transfers to a private workload. Track `assessment.confirmed` and `reference.share` where defined. |
| Diagnosis | 36 | 7 | 36 / 36 / 36 | Commit cause and evidence before any repair. Use `diagnosis.solved`. Also report first repair success and edits to the registered repair. |
| Hard Discovery | 35 | 6 | Separate regression set | Keep the original ranked protocol, report `assessment.points` and confirmations against trial 2. |
| Search | 15 | 7 | Development only | Tune prompts and build donor history here. Exclude from the evaluation total. |

Historical success counts come from the [archived comparison](https://github.com/jaideepray1989/instinct/blob/13d20b9078ec96e8a6957cf08e75974f7330bbe3/examples/researchers/paired.csv). They tell us where a binary metric may saturate. They do not predict the success rate of Astra Max. On Transfer, 28 tasks target quality and 7 target efficiency. On Plateau, the split is 17 and 4. Apply the existing quality gates to all efficiency comparisons.

## Policy matrix

Use the same fixed model version, reasoning effort, temperature, trusted implementation menu and released data in every arm. Start with the following four.

| Arm | Input to the researcher | What the comparison measures |
|---|---|---|
| A. Plain Max | Independent proposals under the native task budget | End-to-end baseline |
| B. Matched independent generation | Two independent proposals plus the same backup, with a self-critique step instead of KB evidence | Extra proposal and review effort, B minus A |
| C. Paper reflection | Retrieve from `kb/papers` using both plans, reflect, adapt and filter | Value of external paper evidence, C minus B |
| D. Combined reflection | Same process using `kb/combined` | Value of prior experiment outcomes, D minus C. Overall value of evidence, D minus B |

For B–D allocate identical call, token, context, candidate, probe and training limits. Use the same task-specific code space in each arm. The independent arm may use a mechanism without citing a paper. Keep names and origins out of the ranker, give it the same released history and evidence format, and count actual costs. Use a fixed number of proposal slots before filtering. Fill rejected or absent proposals with the same precommitted independent reserves across arms. No extra attempts or free fits. Report the frequency of replacement, fallback, abstention and empty recall.

- **Generation on Transfer.** Before edits, use the two opening plans for recall. Save two eligible alternatives. Keep the same six independent edits across arms and rank alternatives against the seventh draft before fitting it. Start with the registered configuration space, keep fixed training budgets and avoid importing Discovery-specific code that expects a different input shape.
- **Thread burst on Plateau.** Start at the supplied stall. Draft the first rescue pair and use both plans with the released failed trials. Keep the lead fixed and allow the reviewer to change only the second proposal before fitting the pair. Generate the last pair using the same independent policy, with each arm’s new public feedback. Measure the whole trajectory, including failures to intervene. This tests one consultation. A later timing ablation may move it to the last rescue pair.
- **Decision tests.** For Interactions and Diagnosis compare two proposed explanations against a backup before committing a prediction. Each explanation must name an allowed label, a mechanistic reason and a falsifying observation. Include no observed repair or interaction outcomes in retrieval. Run identical registered interventions for all prediction arms where possible. Never let memory select an unregistered repair or skip a factorial arm.
- **Additional controls.** Use a matched, unrelated evidence packet within the same family to detect distraction. Compare ranking with a precommitted uniform draw from the same candidate set **including the backup** in both arms. Keep the reviewer blind to provenance. Train alternate choices only in separate six-, seven- or four-edit sessions. Label these ablations exploratory.

## Prevent target leakage

The original comparison history contains 310 measurements from 31 of the 35 Transfer targets. A fresh test pack cannot remove this historical information. The two new snapshots share 49 literature notes relevant to at least one retained family. The combined snapshot adds 92 matched single-axis validation comparisons, grouped into 59 reversible records, from ten explicitly named current Search simulations. They include favorable, adverse and mixed two-seed changes in predictive quality. They provide no measured size advantage. The remaining five Search tasks were excluded as evidence donors because they reuse Python or Wine sources or the 16-token generator. The kit excludes every evaluation suite from the experimental donor history. No target ID appears in that history.

Keep the same two-call memory interface. The operator supplies only the chosen snapshot and a sanitized participant packet. Never expose this kit’s roster, prior metrics, solution files, hidden shifts, scorer or private data to a researcher. Keep decision contexts separate and bind votes to the task, history and exact candidate source hashes. History IDs are local to each snapshot. Record the evidence actually selected and used. The default reader requires directly matching history. A cross-task analogy needs an explicit donor, intervention, limitation and proposed test. If no historical comparisons are retained, D minus C cannot establish that experimental experience helped.

No-overlap by task ID does not rule out related generators, prior model exposure or common source examples. Review source groups before committing the analysis and repeat it with each group omitted. Hold back whole source groups for future confirmation. Do not add newly tested outcomes to the KB mid-round.

## Analysis before looking at results

1. Precommit D versus B for Plateau rescue and Interactions prediction as separate primary tests. Both use binary endpoints. Keep Transfer, Diagnosis, comparisons with A and C, and all subgroup analyses secondary. Use every task including ties, missed opportunities and failures. Retain valid independent fallbacks. Score an unusable final session as an unsuccessful task and report it separately.
2. In one frozen round, pair the same task, model settings, starting state, evaluation pack and refit seeds across arms. Record all locks before scoring. Report wins, ties, losses, absolute success-rate differences and paired task bootstrap intervals. Use two-sided exact McNemar tests on discordant tasks and Holm correction across the two primary comparisons. Require both a positive effect and corrected p below 0.05 for a suite-specific improvement. Shared-source dependence can invalidate a task-level test. Include a source-cluster sensitivity analysis and qualify discordant conclusions.
3. With 21 Plateau cases, six net rescues with no losses give an unadjusted two-sided p of 0.03125. Seven wins and no losses give 0.015625. Do not stop early if a threshold is crossed. Three independent researcher draws are useful for replication. Predeclare the first as the primary round and report all three, aggregating repeated draws within task for sensitivity. Avoid counting draws, arms or refits as independent tasks.
4. Evaluate the 49 primary tasks first. The two suites require 168 edits per arm per draw. Four arms require 672 edits per draw before caching duplicate fits. The full 120-task extension requires 665 edits per arm per draw. Report task-family changes, severe losses, invalid proposals, time, tokens and interventions. Do not average points, prediction accuracy and repair success together.
5. A wider claim needs genuinely fresh tasks. Develop new bottlenecks with competing explanations, previously unseen shift mechanisms and new data sources. Freeze the KB and prompts before releasing task packets. Use the first round’s discordance rate to size a new paired test for a prespecified minimum worthwhile benefit. Keep null and negative results.
