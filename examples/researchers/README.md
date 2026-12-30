# Benchmark Ada, Bo and a hybrid researcher

Does switching strategies after two unsuccessful experiments help? **Ada** makes targeted changes. **Bo** tries different designs early. **Hybrid** starts with Ada and hands the remaining edits to Bo after a plateau. Each policy gets exactly the same budget, starting models, validation seeds and held-out workloads.

Run these commands from the checkout root. The policies are Python programs written from the [role prompts below](#role-prompts). They include task-specific hypotheses. Running them needs no model API or GPU.

Try [ranked memory](../../docs/ranked-memory.md) to preserve five independent experiments and let a paper-inspired candidate compete for the sixth. The walkthrough includes the measured architecture blocks and an offline training example.

For Hard Discovery, see how the agent [uses both research plans to recall, adapt and filter ideas](AGENT.md#how-the-agent-uses-both-research-plans) at [opening](AGENT.md#generate-one-paper-grounded-opening-experiment) or [after a stall](AGENT.md#when-thread-burst-memory-is-used).

## Inspect the 240-task comparison

Python 3.10 or newer can summarize [the recorded outcomes](paired.csv) without installing anything.

```bash
python -m examples.researchers replay
```

| Category | Tasks | Ada successes | Bo successes | Hybrid successes |
|---|---:|---:|---:|---:|
| Search, Transfer and Plateau | 100 | 68 | 70 | 68 |
| Diagnosis | 50 | 50 | 50 | 50 |
| Hard Discovery | 50 | 24 | 21 | 23 |
| Interactions | 40 | 25 | 17 | 25 |
| **Total** | **240** | **167 (69.6%)** | **158 (65.8%)** | **166 (69.2%)** |

Hybrid gained 3 successes and lost 4 against Ada, with 233 ties. Against Bo it gained 17 and lost 9, with 214 ties. Hybrid keeps Ada's pre-edit predictions, so the eight extra correct Interactions predictions over Bo came from Ada before any switch.

Hybrid switched on 182 tasks. It selected Bo's model on 37, including 12 where Ada independently found the same design. On 12 other tasks, giving up Ada's later edits changed the selection even though no Bo design won. All four losses against Ada occurred in that last group. This one round gives little evidence of an advantage from switching.

**Scope.** The CSV records one paired round at [afdef4d](https://github.com/jaideepray1989/instinct/commit/afdef4ddfb26f5574f4e2d42c95351983895cca2). Replay recomputes totals from per-task outcomes. A fresh run uses the current checkout and new private samples. The [Search update](https://github.com/jaideepray1989/instinct/commit/906281c02cbc75511fddf42ee76cfedc7a235bd7) changed training and menus and replaced three task IDs. The grid policies here support those changes. Compare policies **within** the same run.

## Train one task

Use [the CPU setup](../../docs/quickstart.md#train-and-score-a-model) on Linux x86-64 with Python 3.12. After activating your environment, run the following commands in one shell.

```bash
python -m pip install -r benchmark/autoresearch/requirements.txt
work=$(mktemp -d)
task=discovery.tabular.phase-lock
python -m examples.researchers run --task "$task" --out "$work/one"
python -m examples.researchers replay "$work/one/paired.csv"
python -m json.tool "$work/one/$task/routes.json"
```

On this task, the archived incumbent had a validation RMSE of 0.04899. Ada's first two edits gave 0.36018 and 0.04986. Both missed. Bo then tried a shared Fourier representation across sensors and reached 0.03506. The evaluator locked this model. Held-out RMSE fell from 0.06564 to 0.04214 on one sample and from 0.05979 to 0.04103 on the other.

Look for `Hybrid.first_bo` in `routes.json`. Edit 3 is trial 5 because Discovery starts with two fixed trials. In `Hybrid.json`, compare `lock.selected` with the hypotheses and validation scores in `trials`. In `Hybrid.score.json`, inspect `assessment.test` for the paired refits on each sample.

## Scale up

Repeat `--task` to select several tasks, or use a suite or the full benchmark. Each command needs a new output directory outside the checkout. The full run trains 720 sessions with 4,140 proposed edits. Adjust `--workers` for the CPU capacity available.

```bash
python -m examples.researchers run --suite discovery --workers 4 --out "$work/discovery"
python -m examples.researchers run --all --workers 4 --out "$work/all"
```

[The runner](runner.py) prepares the same data for all three policies and writes every selection commitment to `receipts.json` before scoring any task. Search uses a public test split. The other suites use fresh private data. Hard Discovery uses two independent packs. Each pack has three paired refits. Keep the output directory private. It includes held-out data and evaluator seeds.

**Trust boundary.** This local example executes the bundled Python policies in the evaluator environment. The Discovery scorer accepts their reviewed model templates. For external agents, follow the [blind evaluation guide](../../docs/evaluation.md) and [security guidance](../../SECURITY.md). Give them only their participant packet and permitted feedback. Review all submitted code before execution.

## How to read the scores

[The scorecard](scorecard.py) assigns one success per task using the suite's criterion. The total is a summary for this experiment. The separate confirmed-gain columns measure improvements in the selected architecture, even when a prediction was wrong.

| Suite | New edits per task | Success criterion |
|---|---:|---|
| `search` | 7 | Confirmed gain over the starter |
| `transfer` | 7 | Confirmed gain on shifted data |
| `plateau` | 4 | Confirmed gain over the supplied incumbent |
| `diagnosis` | 7 | Correct cause, registered repair and confirmed gain |
| `discovery` | 6 | Confirmed improvement over the incumbent on both packs |
| `interactions` | 3 | Correct pre-edit prediction of the interaction class |

See the [scoring rules](../../benchmark/autoresearch/SCORING.md) for thresholds. Hard Discovery points measure the size of the gain and penalize severe regressions. Current grid results also include the menu comparison under `reference` in the score JSON. The historical summary uses the criteria above.

## How to adapt the experiment

- [The router](router.py) starts at the best eligible validation gain in the fixed history with zero misses. A strict improvement resets the count. Ties, losses, rejected trials and quality-gate failures each count as one miss. After two consecutive misses Bo takes the next available edit and stays in control. Both researchers' candidates remain eligible for selection.
- For menu tasks, [Ada](policies/ada_grid.py) and [Bo](policies/bo_grid.py) see all earlier choices. Their `predict` functions commit a cause or interaction class before editing. Hybrid always uses Ada for that prediction.
- For Discovery, [Ada](policies/ada_invent.py) and [Bo](policies/bo_invent.py) return PyTorch source. After a switch Bo sees the two fixed trials and its own probes so its representation indices stay aligned.
- To test a different strategy, change a policy's `propose(packet, metadata, history)` function. Return a complete configuration or model source together with a hypothesis. The evaluator charges a rejected submission against the budget. A Python exception in the generator stops the run. Freeze your policy before drawing a new evaluation sample.

## Role prompts

These prompts seeded the two implementations. The comparison measures those fixed implementations on these tasks. It does not estimate variability across independent responses to a prompt.

**Ada**

> You are Ada, a hypothesis-driven ML researcher. Diagnose the bottleneck in the current architecture before proposing changes. Prefer minimal, interpretable interventions grounded in the task's structure. Change one mechanism at a time where possible. Learn from each validation outcome, preserve what works and only combine improvements when justified by the evidence. For open-ended design, encode a precise inductive bias in a small trainable network.

**Bo**

> You are Bo, an exploration-driven ML researcher. Seek diverse explanations and cover structurally different regions of the design space early. Challenge the incumbent with bold, complementary mechanisms. Use validation outcomes to concentrate later experiments on promising combinations and escape local optima. For open-ended design, consider alternative representations, nonlinear interactions and parallel pathways within the resource budget.
