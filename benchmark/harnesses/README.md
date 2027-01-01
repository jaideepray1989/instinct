# Harness Optimization

**One task is one research harness to improve.** A harness pairs a prompt with a tool policy for a specific research or tool-use job. **Unoptimized** is the original prompt and tool policy, before any search. The researcher tries edits on training examples and returns a single version selected on development examples. That same version runs unchanged on every test example.

There are **12 tasks in two tracks**. Each harness contributes one sixth of its track score. The scores use different metrics and are reported separately.

| Track | Harnesses | Inputs | Command |
|---|---:|---|---|
| [Architecture research](#architecture-research) | 6 | 240 ML architecture examples | `python -m benchmark.harnesses replay --track architecture` |
| [OSS tool use](oss/README.md) | 6 | 240 examples from BFCL, API-Bank and When2Call | `python -m benchmark.harnesses replay --track oss` |

The default [Resilience study](oss/resilience/README.md) requires a correct tool decision and two execution plans under changing conditions. Use `--difficulty hard` for the [single-plan study](oss/hard/README.md). Both use GPT-6 Luna at low reasoning effort. The original `--difficulty standard` scores just the decision at medium effort. All three settings use the same six harnesses.

## Try it offline

Run from the checkout or [benchmark kit](../../docs/kit.md) with Python 3.12 or newer. No model endpoint, packages or training are required for replay.

```bash
python -m benchmark.harnesses list
python -m benchmark.harnesses show --task plateau-rescue
python -m benchmark.harnesses replay
python -m benchmark.harnesses inspect --task plateau-rescue --episode discovery.tabular.load-zone
```

## Architecture research

| Task | What the harness must do | Train | Dev | Test | Pilot limit |
|---|---|---:|---:|---:|---:|
| [`batch-planner`](workflows.py) | Shortlist two architectures for parallel training, before seeing any results. | 21 | 10 | 22 | 0 |
| [`plateau-rescue`](workflows.py) | Route follow-up experiments, decide when to stop and choose whether to replace a strong incumbent. | 29 | 12 | 30 | 3 |
| [`compression-gate`](workflows.py) | Filter by model size and check the quality loss before shipping a smaller model. | 7 | 5 | 11 | 2 |
| [`adapter-triage`](workflows.py) | Probe one encoder repair and prescribe one adapter, which may differ from the one tested. | 21 | 7 | 22 | 1 |
| [`replication-reviewer`](review.py) | Predict whether a fixed challenger will reproduce a material gain. | 88 | 12 | 88 | 1 |
| [`interaction-auditor`](review.py) | Predict if the joint intervention beats both single changes after measuring the joint and one single. | 17 | 9 | 14 | 2 |

The [task definitions](suite.py) specify the unoptimized harnesses, available actions, examples and metrics. Some examples serve more than one job. The [shared split](splits.json) has 95 training, 46 development and 99 test examples. Every job uses each example in the same role. The [split generator](split.py) groups 38 interaction examples with their source problems and keeps whole Diagnosis families together because their blind descriptions are similar. It uses a fixed hash order within source and objective groups. Each task uses at most 12 development examples so the optimizer can afford multiple complete comparisons.

## Results with GPT-6 Luna

**The unoptimized harnesses had the highest mean score.** Both optimizers improved replication forecasts. Both also learned the same early stopping policy on plateau rescue, where they lost 8.60 points on test examples.

| Harness | Unoptimized | GEPA | Harness², supervised |
|---|---:|---:|---:|
| Batch planner | 45.45 | 45.45 | 45.45 |
| Plateau rescue | 69.51 | 60.91 | 60.91 |
| Compression gate | 79.73 | 73.05 | 79.22 |
| Adapter triage | 56.17 | 55.74 | 57.90 |
| Replication reviewer | 85.80 | 89.58 | 89.20 |
| Interaction auditor | 85.71 | 83.33 | 85.71 |
| **Mean out of 100** | **70.40** | **68.01** | **69.73** |
| Change from unoptimized | — | −2.38 | −0.66 |
| Improved / tied / regressed | — | 1 / 1 / 4 | 2 / 2 / 2 |

Scores average test examples within a run, then three optimizer seeds (17, 41 and 73), then the six harnesses. Differences use unrounded values. Harness² led GEPA by **1.72 points**, winning three tasks, tying two and losing one. The seeds share Luna outputs and test measurements. Six tasks and small development sets give limited evidence about other researchers or workloads.

Development and test results diverged. GEPA gained 11.67 points on development examples and supervised Harness² gained 15.48. For example, on [load zone](../autoresearch/discovery/quality/tabular/load-zone.md), the unoptimized plateau harness tested designs 4 and 3 and chose 3. Both fitted harnesses tested 1 and 5 and stopped when 5 cleared the pilot threshold. Design 3 was next in their queue. Its test RMSE was 0.04338 and 0.04192 on the two packs. Design 5 reached 0.20711 and 0.22990. Lower is better. Use `inspect` above to reproduce this trace.

[Optimized artifacts and development curves](results/plan.json) · [Paired test measurements](results/panels.json) · [Score calculation](evaluation.py) · [Aggregation](report.py)

## Run your own researcher

### Export and score one artifact

```bash
work=$(mktemp -d)
python -m benchmark.harnesses export --task plateau-rescue --method unoptimized > "$work/unoptimized.json"
python -m benchmark.harnesses export --task plateau-rescue --method gepa --seed 17 > "$work/fitted.json"
python -m benchmark.harnesses score --task plateau-rescue --candidate "$work/fitted.json"
```

A submission has exactly two editable fields. For example, GEPA returned this plateau harness.

```json
{
  "prompt": "Does this simple change address the main bottleneck without overfitting?",
  "tools": "Stop on the first material win, otherwise continue in rank order up to three."
}
```

Use the exact texts from `show --task plateau-rescue` to make an alternative. The runner maps each instruction to an executable rule and enforces the pilot limit. Arbitrary instructions, Python code and per-example overrides are rejected. Use training and development feedback to select a submission. The `score` command reads published test results, so using it to tune the harness invalidates a held-out comparison.

### Implement an optimizer

The [research function](experiment.py) gives a trusted Python callback training and development IDs, the unoptimized harness, an evaluator, the allowed changes, a budget and a seed. The evaluator returns a normalized score and a trace. The callback returns one artifact and optional statistics. This example compares all four prompts with the original tool rule on a single task.

```python
import json
from statistics import mean

from benchmark.harnesses.experiment import research
from benchmark.harnesses.suite import CATALOG, Suite


def prompt_sweep(train, dev, unoptimized, evaluate, variants, budget, seed):
    candidates = [{**unoptimized, "prompt": p} for p in variants["prompt"]]

    def score(candidate):
        return mean(evaluate(key, candidate)[0] for key in dev)

    return max(candidates, key=score), {}


result = research(Suite(), CATALOG["plateau-rescue"], prompt_sweep, seed=17)
print(json.dumps(result["artifact"], indent=2))
```

For a blind evaluation, run the researcher outside the evaluator and expose only the training interface. The checkout contains answers. Python callbacks are trusted local code and have no sandbox. See [security guidance](../../SECURITY.md).

### Refit GEPA and Harness²

The architecture track uses the same [frozen menus and validation inputs](../harness/published/) as the architecture selection study. Offline optimization and replay use those exact inputs on the current checkout. For fresh CPU refits of the historical benchmark, check out source revision `0669fbf0fc9d83e8b56590858b132bfc348c2b16` in a separate worktree and run the commands below there; the latest AutoResearch protocol is not interchangeable with the published one.

Use Python 3.12 on Linux x86-64. Install the pinned [optimizers](../harness/requirements.txt) and [CPU packages](../autoresearch/requirements.txt). The latter are needed for fresh test measurements. Use a new directory outside the repository for each study.

```bash
python -m pip install -r benchmark/harness/requirements.txt -r benchmark/autoresearch/requirements.txt
work=$(mktemp -d)
python -m benchmark.harnesses run --task compression-gate --out "$work/one" --workers 4
python -m benchmark.harnesses replay --folder "$work/one"
```

Omit `--task` for all six architecture harnesses. Use `--track oss` for the separate [tool-use track](oss/README.md), which needs no CPU refits. To separate optimization and evaluation, use these commands.

```bash
python -m benchmark.harnesses optimize --out "$work/all" --workers 4
python -m benchmark.harnesses refit --folder "$work/all" --workers 4
python -m benchmark.harnesses replay --folder "$work/all"
```

Keep `private-panels/` on the evaluator machine. Only `plan.json` and `panels.json` are required for replay. Fresh evaluation samples new private data and can change the scores.

## What was optimized

**Fixed model.** The executor uses the [960 cached GPT-6 Luna rankings](../harness/rankings.json) collected at medium reasoning effort from blind architecture descriptions. Four prompt choices guide the ranking toward general promise, simplicity, interactions or generalization. Each job has six editable tool policies. Some choices produce identical behavior on a given menu. This is a constrained prompt and tool search. The optimizer edits are deterministic, and no new Luna calls or model training occur during search. Each prompt has one recorded ranking per example, so sampling variation can affect prompt comparisons.

**Equal deployment conditions.** Each of the 36 independent fits starts with an empty history. Each optimizer can spend 192 harness executions across training and development, including repeated calls. GEPA used 3,284 and Harness² used 3,402 of 3,456 available executions apiece. Each frozen harness gets one execution per test example under the same task-specific pilot ceiling. Actual pilot use can vary. Token use, pilot counts and elapsed time can differ under this cap.

**[GEPA](../harness/evolution.py)** uses upstream GEPA 0.1.4 with Pareto selection. It alternates prompt and tool edits, compares parent and child on two training examples and runs a full development pass after strict improvement. It returns the best development candidate.

**[Harness²](../harness/google.py)** uses the Google Research parallel schedule with `k=1` and its experience library. We adapted it for supervised optimization of a reusable artifact. Each two-example training batch gets the unoptimized harness, an independent prompt edit, an independent tool edit and a composition. The editor receives training rewards and carries paired gains forward through the library. It ranks distinct edits and compositions by average training gain over the unoptimized harness. About one third of the budget is reserved for development selection, including the unoptimized harness. This differs from [upstream Harness²](https://github.com/google-research/harness2/tree/6868817518876de8fd170c6a8354daca273b6191), which supports adaptation without ground-truth feedback.

Both [editors](fit.py) try unseen variants first. They then prioritize average paired gain with an exploration bonus of `(1 - parent score) / sqrt(observations)`. GEPA tracks comparisons by parent and field. Harness² compares each edit with the original harness. Neither editor gets test feedback.

## How scoring works

A pilot exposes only a validation measurement from seed 209, expressed as a gain over the incumbent. Train and development rewards use validation seed 331, withheld from the trace. Both seeds contributed to the construction of some historical menus. New test outcomes come from a separate [CPU evaluator](../harness/refit.py). It measures the entire menu regardless of which designs the optimizers choose. This permits scoring additional artifacts on the same test data.

The published run used 2,475 model fits over 99 test examples. Each design including the incumbent gets three paired fits per test pack. Search uses the public test split. Other sources use new private samples. Discovery gets two independent packs. Scores use the three-fit mean for each model and average the two pack scores on Discovery. The test panels were computed independently in parallel with optimization. The fitting process never reads them. Replay verifies the ranking and split fingerprint, development scores, cost curves, decision lock and panel integrity.

| Job | Credit on one example, before scaling to 100 |
|---|---|
| Batch planner | Fraction of the best competing designs in the shortlist. With a unique winner this is a hit or miss. |
| Plateau rescue | Nonnegative quality gain divided by the best available gain. Multiply by 1, 0.95 or 0.90 for one, two or three pilots. |
| Compression gate | Fraction of the best feasible size reduction. A loss or RMSE increase above 5%, or an accuracy or NDCG drop above 0.02, earns zero. |
| Adapter triage | Fraction of other repairs beaten, counting ties at half credit. |
| Replication reviewer | Correctly predict whether the generic prompt's top design gains more than 1% in loss or RMSE, or 0.002 in accuracy or NDCG. The challenger stays fixed when the prompt changes. |
| Interaction auditor | Correctly predict whether the joint change strictly beats both singles, regardless of the incumbent. |

For rescue and compression, keeping the incumbent earns full credit before any pilot discount when no improvement is available. Quality pilot units are 1% of incumbent loss or RMSE, or 0.002 absolute accuracy or NDCG. Compression uses the permitted quality loss as one unit.

The earlier [architecture selection study](../harness/README.md) allowed adaptation during test and counted individual architecture problems. Its confirmation rates answer a different question and remain available via `python -m benchmark.harness replay`.
