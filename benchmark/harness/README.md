# Architecture selection study

This earlier study counts architecture problems and allows test-time adaptation. For the 12 tasks where the researcher optimizes a reusable harness, see [Harness Optimization](../harnesses/README.md) and run `python -m benchmark.harnesses replay`.

Can a researcher improve the models it selects by changing its **prompt** and **tool calls**, with model weights fixed? This suite compares two ways of spending a limited number of experiments. [GEPA](https://github.com/gepa-ai/gepa) learns a reusable harness from other tasks. [Harness²](https://github.com/google-research/harness2) adapts the harness on the task in front of it and carries lessons to the next task.

All 240 Instinct architecture tasks contribute once per order. Here every task asks the same question. Which proposed architecture, if any, improves on the supplied model? The 1,388 choices come from measured interventions. This suite tests selection from a menu. Free-form research, diagnosis and interaction forecasts have [separate evaluations](../autoresearch/README.md).

## Try the benchmark

Run from the checkout root. Python 3.12 or newer is enough to replay the published decisions, recompute the scores from matched refits and inspect the individual calls.

```bash
python -m benchmark.harness replay
python -m benchmark.harness inspect --task search.dnn.bundle --seed 17
```

The [published input snapshot](published/) freezes all 240 menus, their two-seed validation measurements, blind problem descriptions, and evaluator protocol commitments at source revision `0669fbf0fc9d83e8b56590858b132bfc348c2b16`. Both architecture-harness studies use it, independent of later AutoResearch recalibrations. The existing rankings, optimization locks, paired outcomes and report are unchanged. The snapshot is verified against the original plan menu hash and model-input packet hash.

Each method in `inspect` shows the prompt, tool rule and two measured probes. Index 0 keeps the incumbent. The `inv1` and `dom1` blocks show Harness²'s intermediate proposals. The evaluator scores only the final choices and the prespecified controls.

## Results with GPT-6 Luna

**Harness² confirmed 57.22% of tasks, compared with 50.69% for GEPA.** Harness² spent four times as many probes on each test task. A fixed portfolio using the same eight test probes reached 60.42%, the best result in this comparison.

| Policy | Probes per test task | Order 17 | Order 41 | Order 73 | Mean success |
|---|---:|---:|---:|---:|---:|
| Unchanged | 2 | 121/240 | 121/240 | 121/240 | 50.42% |
| GEPA | 2 | 124/240 | 121/240 | 120/240 | 50.69% |
| Harness² | 8 | 138/240 | 137/240 | 137/240 | 57.22% |
| Fixed portfolio | 8 | 145/240 | 145/240 | 145/240 | 60.42% |

Across the three orders Harness² gained 56 confirmations and lost 9 against GEPA, with 655 ties. The difference was **+6.53 percentage points** (95% paired task interval +3.89 to +9.31, whole-family sensitivity +3.06 to +9.43). GEPA was +0.28 points above the unchanged researcher (−2.36 to +2.92). These are repeated measurements of 240 tasks.

| Source | Tasks | Unchanged | GEPA | Harness² | Fixed portfolio |
|---|---:|---:|---:|---:|---:|
| Search | 20 | 70.00% | 65.00% | 80.00% | 80.00% |
| Transfer | 50 | 64.00% | 67.33% | 72.00% | 72.00% |
| Plateau | 30 | 20.00% | 23.33% | 24.44% | 26.67% |
| Diagnosis | 50 | 30.00% | 30.67% | 44.67% | 58.00% |
| Hard Discovery | 50 | 46.00% | 44.67% | 49.33% | 50.00% |
| Interactions | 40 | 77.50% | 75.83% | 77.50% | 77.50% |

**Where the gap came from.** The portfolio tested 3.59 distinct alternatives per task on average, versus 2.94 for Harness². On Diagnosis the menu contains seven or eight possible repairs. That suite accounted for 20 of the portfolio’s 23 net additional confirmations over Harness². On the other 190 tasks the portfolio scored 61.05% versus 60.53% for Harness². This breakdown is descriptive. It suggests that coverage deserves a control in future studies.

**Prompt and tool effects.** With the optimized prompt alone, GEPA scored 50.42% and Harness² 54.72%. With the optimized tool rule alone, their scores were 50.56% and 53.75%. We reset the other component after fitting. The two effects need not add up.

**Cost.** GEPA used 2,020 training and development executions plus 720 test executions. Harness² and the fixed portfolio each used 2,880 test executions. Repeated probes count against the budget. We performed 2,160 individual CPU fits across the locked selections, component checks and incumbents after sharing identical fits.

### A tool call that changed the result

On [search.dnn.bundle](../autoresearch/search/quality/dnn/bundle.md) in order 17, GEPA tried two feature-gap models of widths 16 and 8. Neither beat the incumbent pilot NDCG@10 of 0.76885. The Harness² prompt edit reversed their order. The tool edit tried a different representation on the second call, squared features at width 8. Pilot NDCG@10 reached 0.77386. The model used 65 elements versus the incumbent’s 449, and held-out mean NDCG@10 rose from 0.73276 to 0.73908 with three paired wins. Run the `inspect` command above to trace this selection.

## Run a fresh comparison

Use Python 3.12 on Linux x86-64. The default run reads the saved language model rankings and uses both upstream optimizers. It needs no model API key. For a quicker first run, add `--family tabular` to hold out just the 26 tabular tasks.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/harness/requirements.txt
python -m pip install -r benchmark/autoresearch/requirements.txt
work=$(mktemp -d)
python -m benchmark.harness run --out "$work/study" --workers 4
python -m benchmark.harness replay --folder "$work/study"
```

To separate optimization from judging, run `python -m benchmark.harness optimize --out "$work/new" --workers 4` with only the harness dependencies, then `python -m benchmark.harness refit --folder "$work/new" --workers 4` with the CPU dependencies. A full run uses 21 independent optimization streams and retrains each unique locked model. Keep run directories outside the checkout. They contain evaluator-only workloads and seeds. Share only `plan.json` and `refits.json`.

## What changes

Each execution spends two calls to `probe(model)`. The first call tests the highest-ranked architecture under the chosen prompt. The second tests a different architecture according to the chosen tool rule. The executor keeps the largest eligible pilot gain across both calls and the incumbent. Ties retain the earlier choice.

| Index | Prompt focus | Second tool call |
|---:|---|---|
| 0 | General promise | Test the next model in prompt rank order |
| 1 | Simplicity and overfitting | Test the most structurally different model |
| 2 | Expressiveness and interactions | Test a close variant after a gain, otherwise diversify |
| 3 | Inductive bias and generalization | Test the smallest remaining model for compression or the largest for quality |

The two columns vary independently, giving 16 harnesses. Similarity is Jaccard overlap of configuration fields or words in the proposed mechanism. The [frozen executor and editors](policy.py) use explicit rules. The [language model](ranking.py) ranks proposals. It does not write editor code or invoke a general-purpose agent runtime.

**Language model.** We used GPT-6 Luna (`gpt-6-luna`, medium reasoning effort) as the underlying researcher. We used a separate session per prompt, with 20 packets of 12 tasks in each session. Each packet contained task descriptions, architecture descriptions, model sizes and objectives. Choices were ordered by content hash and labeled with letters. No outcomes were included. We checked that each answer ranked every option exactly once and requested corrections for malformed responses only. Both optimizers consumed the same [960 frozen rankings](rankings.json).

Luna supplies the architecture preferences. A deterministic executor implements each selected tool strategy and observes pilot feedback. The editors use a fixed action space and receive no new Luna completions during optimization. Repeated task orders therefore measure sensitivity to the optimizer run, with prompt responses held fixed. There is one set of responses for each prompt, so differences between prompts can include sampling variation.

## What each optimizer sees

The comparison leaves out one architecture family at a time. Each of seven folds starts with the same generic prompt and next-ranked tool rule. Seeds 17, 41 and 73 vary the task order, GEPA minibatches and development split. Each task belongs to the test stream of exactly one fold per seed. A pilot reveals the archived validation fit at initialization 209. The other validation fit, 331, stays outside the researcher trace. Both are public benchmark measurements, so blind use requires restricting the agent's access to the evaluator.

- **[GEPA 0.1.4](evolution.py)** uses the upstream Pareto selector, alternating prompt and tool edits. A deterministic mutation callback prioritizes changes using the weaker trace in a two-task minibatch. The optimizer accepts strict improvements and evaluates accepted candidates on eight development tasks. Both sets exclude the held-out family. Reward is the fraction of the best available nonnegative gain reached on the two validation seeds. If no option improves, keeping the incumbent receives full credit. The winning development harness runs once on each held-out task.
- **[Google Research Harness²](google.py)** runs the upstream parallel schedule with `k=1`, including its persistent library. Each task gets a base run, an independent prompt edit, an independent tool edit and a composed run. The composer keeps each edit that improved on the base pilot. A lesson records the direction of the observed changes for future tasks with the same suite and objective. Memory resets at every fold and order. No test or second-seed score enters this loop.
- **Unchanged** runs harness (0, 0) once. **Fixed portfolio** runs (0, 0), (1, 1), (2, 2) and (3, 3) and keeps the best pilot result. It controls for spending four executions on each test task without adaptive edits.

**Budget.** For N held-out tasks, GEPA can spend up to 3N train/development executions plus N final executions. It stops early if a full mutation and possible development pass would exceed the allowance. Harness² spends 4N executions directly in the held-out stream. Every execution costs two probes, even for repeated candidates. The cap matches aggregate executions. Test-time access, supervision and editor overhead differ. Cached rankings and validation data avoid paying for identical work twice. This study measures these constrained strategies and cannot establish which optimizer is best with a different executor, editor or inference budget.

## Evaluation

[The task loader](data.py) uses seven random-control edits for Search and Transfer, four non-prefix edits for Plateau, seven or eight adapters for Diagnosis, three factorial changes for Interactions, and six [Ada designs](../../examples/researchers/policies/ada_invent.py) for Hard Discovery. All menus are ordered by a content digest. The supplied reference is the starter, the fixed Plateau incumbent or the hard Discovery incumbent as appropriate.

[The driver](experiment.py) freezes every selection before [refitting](refit.py). Matched models use the same three seeds per workload. Search uses its public test split. The other 220 tasks use fresh private data. Discovery requires a second independent pack. Identical selections share measurements across policies and orders.

A task counts as a confirmed improvement when these [rules](report.py) hold on the two-seed validation mean and each held-out pack.

- Quality needs a 1% loss or RMSE reduction, or 0.002 absolute accuracy or NDCG gain. The candidate must win at least two of three paired test refits.
- Hard Discovery raises these margins to 3% or 0.005 NDCG. No paired error may double and no NDCG loss may reach 0.10.
- Compression needs 1% fewer elements with at most 5% relative loss increase or 0.02 absolute accuracy or NDCG loss. The quality comparison uses the supplied reference alone, including on Plateau.

This success rate is specific to the architecture selection study. The three orders share test data. The paired 95% intervals use 10,000 bootstrap samples, resampling tasks within each suite with all their orders together. A sensitivity check resamples whole families. Neither measures variation across different language models or newly drawn test packs. Component diagnostics reset one field after optimization and keep the other fitted field. These are descriptive checks, since the full policy influenced the edits.

## Collect new Luna responses

The default optimizer reuses published preferences. To collect your own for the historical study, first export just the blind text packets from the frozen snapshot; no ML dependencies are needed.

```bash
python -m benchmark.harness export --out "$work/inputs"
mkdir "$work/answers"
```

Use four separate GPT-6 Luna sessions at medium reasoning effort. For session `p0`, present `inputs/p0/01.txt` through `20.txt` one at a time in order. Give the researcher access only to the text in those packets. Concatenate its lines in `answers/p0.txt`. Repeat with `p1`, `p2` and `p3`. Each task number must appear exactly once per file, followed by a permutation of its option letters. If the model repeats or omits a letter, ask it to correct that ranking using the same packet, without score feedback.

```bash
python -m benchmark.harness collect --responses "$work/answers" --out "$work/rankings.json"
python -m benchmark.harness optimize --cache "$work/rankings.json" --out "$work/new-study" --workers 4
```

Fresh refits of this historical study need the original evaluator, including its data generators and three-seed protocol. Check out `{rev}` in a separate worktree, install the pinned requirements there and run `python -m benchmark.harness refit --cache "$work/rankings.json" --folder "$work/new-study" --workers 4` from that worktree. Replay the resulting files on the current checkout. The refitter rejects changed upstream input or protocol hashes instead of interpreting old indices as revised models.

A benchmark on the recalibrated AutoResearch tasks is a new study: rebuild the menus with `data.load_current_tasks()`, collect fresh model responses against the full new inputs, and use a new selection lock and refit panel. Do not replace the old ranking fingerprint or relabel old outcomes.

Separately, `python -m benchmark.harness.prepare --out "$work/discovery.csv"` retrains the 300 Discovery variants on the two public validation seeds for auditing. CPU differences may affect the last digits.

To test a different prompt, change the text in `ranking.PROMPTS` and rebuild the ranking cache for a new run. To change a tool strategy, update `policy.TOOLS` and its implementation in `follow_up` together. Keep each action inside the same two-probe budget. The scorer accepts only indices into reviewed model menus. Keep untrusted submissions out of the evaluator process. See the [security guide](../../SECURITY.md).

The [paired CSV](results/paired.csv) lists every choice and outcome by task and order. Prompt and tool indices refer to the table above. Export a new run with `python -m benchmark.harness replay --folder "$work/study" --csv "$work/paired.csv"`.

The [optimization record](results/plan.json) contains the selected policies, development curves and lock. The [raw paired measurements](results/refits.json) contain scores only. Replay reconstructs the tool decisions and checks development scores, budgets and locks. Run `optimize` to repeat the actual optimizer searches.
