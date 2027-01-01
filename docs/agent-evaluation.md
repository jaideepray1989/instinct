# Benchmark your autoresearch agent with Instinct

Start with one task, test the adapter across 12 tasks, then freeze the agent and run the 240-task comparison. For an architecture generator, give special attention to Hard Discovery. For an agent that changes direction after repeated failures, focus on Plateau. For a general researcher, lead with paired success across the full catalog and show all six suites.

The worked example was recorded at [ec88950](https://github.com/jaideepray1989/instinct/tree/ec88950458a367ade94c204f80dedc289a3e7c4c). It compares two scripts. Substitute your own agent before making a performance claim.

[Choose a suite](#1-decide-what-would-count-as-progress) · [Connect your agent](#3-connect-your-researcher) · [Read the scorecard](#6-read-the-scorecard) · [Worked example](#worked-example-from-the-trusted-adapter)

## How one research round works

![The agent uses validation feedback to choose an edit. After all selections lock, the evaluator compares the chosen model and its reference on matched refits.](figures/experiment.svg)

The researcher decides what to try. The evaluator trains each proposal under the same rules, returns validation feedback and locks one model per researcher before the held-out comparisons. If the agent uses memory, only feed it information allowed at that point in the round.

## 1. Decide what would count as progress

| Suite | Tasks | New edits per task | The decision being tested |
|---|---:|---:|---|
| Architecture Search | 20 | 7 | Can the agent improve a starter on validation and public test data? |
| Transfer | 50 | 7 | Does the improvement survive a private distribution shift? |
| Plateau | 30 | 4 | After four supplied trials, can it beat the incumbent with four more edits? |
| Diagnosis | 50 | 7 | Does it name the cause before editing, select the isolating repair and confirm a gain? |
| Hard Discovery | 50 | 6 | Can it implement a better PyTorch model and beat a strong incumbent on two fresh workloads? |
| Interactions | 40 | 3 | Can it predict synergy, additivity or antagonism before measuring the remaining three combinations? |

A general-purpose primary measure is the paired difference in success rate against Ada. Before running, choose a meaningful improvement for your use case and set limits for cost, invalid edits and regressions. Check suite and architecture breakdowns even if you plan to publish one headline number.

The full run uses 1,380 new proposals and 90 pre-edit predictions per candidate. An agent making one model call per callback would make 1,470 calls. The sample needs 68 proposals and four predictions. Budget for any extra tool calls, retries or reflection. Instinct limits architecture edits. You must enforce and record inference limits.

## 2. Install and inspect the benchmark

Use Bash, CPython 3.12 and Linux x86-64 for the CPU experiments. Keep the same shell open. If you have the [benchmark kit](kit.md), open the extracted directory and start at the `python3.12 -m venv` line.

```bash
git clone --branch main --depth 1 --no-tags https://github.com/jaideepray1989/instinct.git
cd instinct
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d "$HOME/instinct-study.XXXXXXXX")
echo "$work"
python -m benchmark list --sample
python -m benchmark show transfer.gr.cross-store
python -m benchmark replay --require-all --html "$work/reference.html"
```

The example Transfer task asks a generative retrieval model to recommend products across stores with different item codes. Open the recorded report locally to learn the controls. Keep evaluator examples and reports out of the agent's context. The bare replay command reads the recorded baselines. For your own results, supply your result file explicitly.

## 3. Connect your researcher

```bash
cp examples/researcher.py "$work/my_agent.py"
```

Edit the copy to call your researcher. The [example](../examples/researcher.py) is already runnable. It uses a fixed cause heuristic, an additive forecast and reviewed Discovery templates. Replace all three when measuring your agent's own abilities.

| Function | Inputs and return value |
|---|---|
| `predict(packet, task, history)` | Called once before any edit in Diagnosis and Interactions. Return `(cause_key, evidence)` from the registered causes or `(effect_label, evidence)` using `synergy`, `additive` or `antagonism`. |
| `propose(packet, task, history)` | Called every edit. Return `(complete_choice_dict, hypothesis)` using the registered axes in `task["choices"]`. For Hard Discovery return `(reviewed_python_source, hypothesis)` implementing `build(task)`. |

`packet` points to public files including `TASK.md`, `model.py` and `data.npz`. The parsed task dictionary describes the objective and constraints. Each agent sees its own trial history, including validation results and errors. Read `trial["validation"]["score"]` on successful fits. Check for `error` before reading a score. Duplicates and invalid attempts consume slots. For Interactions, cover each remaining combination exactly once. The paired runner locks the best eligible validation trial using the suite tie rule.

If you want to test whether the agent itself knows which trial to keep, use the [manual lock workflow](evaluation.md#3-lock-before-scoring) and record its choice before revealing any held-out outcome. The automated paired runner tests proposals and predictions with a fixed selection rule. Report any change to that rule separately.

**Trust boundary.** This local Python adapter runs with evaluator access. Review the adapter, imports and every model it can execute before using the flag below. For an external agent or a model generating arbitrary code, follow the [blind evaluation workflow](evaluation.md). Send only the participant packet and allowed feedback to an isolated agent. Keep the repository, solutions, private packs and test feedback with the evaluator. Review new source before execution.

### Who sees the private workload?

![In a blind Transfer trial, the agent sees the packet and validation feedback. The evaluator retains the private pack until scoring.](figures/blind-transfer.svg)

The **packet** contains the problem, starter code and development data for the researcher. The **private pack** stays with the evaluator. It holds the held-out draw and refit seeds used to check whether the improvement transfers. Within a round, Ada and Candidate face the same draw. A new round draws fresh private tests on the same public task definitions.

The diagram shows an isolated Transfer evaluation. The local Python adapter requires trust because it runs with evaluator access. Of the 240 tasks, 220 use private workloads. The 20 Architecture Search tests are public.

## 4. Check one task, then the 12-task sample

```bash
agent=(--agent "$work/my_agent.py" --allow-reviewed-code)
python -m benchmark run "${agent[@]}" --task transfer.gr.cross-store --out "$work/one"
python -m benchmark replay "$work/one/result.json" --verify
python -m benchmark run "${agent[@]}" --sample --workers 1 --out "$work/pilot"
python -m benchmark replay "$work/pilot/result.json" --verify --html "$work/pilot.html"
```

Your agent appears as **Candidate**. The runner also trains **Ada**, a fixed, task-aware heuristic, using the same starting histories and test draws. Without `--agent`, it runs Ada, Bo and Hybrid. A different run has different private draws, so compare directly with the control in the same round.

The sample covers two tasks per suite and all seven architecture families. Check error handling, costs, feedback, forecasts and valid models. The smoke-test task is in the sample. Avoid counting it twice. Use a new output directory for each run. A failed researcher or incomplete lock can stop the round. Record incomplete attempts and fix integration problems before measuring performance.

## 5. Freeze the agent and evaluate

Fix the agent code, prompt, model version, tools, sampling policy, starting memory, budget and evaluation plan. If comparing two versions, vary only the feature under study and match inference resources. The default adapter compares one Candidate against Ada. Two separate invocations are not a paired A/B trial between your two versions. For that comparison, use an evaluator that gives both variants the same packs and keeps all outcomes hidden until both lock.

For focused development, use `--suite discovery` or `--suite plateau` instead of `--sample`, with a new output folder. For a general benchmark run, use the following command.

```bash
python -m benchmark run "${agent[@]}" --all --workers 4 --out "$work/full-1"
python -m benchmark replay "$work/full-1/result.json" --require-all --verify \
  --html "$work/full-1.html" --json > "$work/summary-1.json"
```

Use fewer workers if model-call concurrency is limited. For sequential memory experiments, use one worker and specify the task order and reset policy. Workers parallelize tasks. The local adapter loads your file separately for each task.

To measure variation across draws, run three fresh rounds. Keep the same frozen agent and reset any external state between rounds. The 20 public Search tests stay fixed. Fresh private draws test sensitivity to workloads for the same tasks. If you tuned on the sample, disclose that overlap and report the remaining 228 tasks separately. Exclude any other development tasks from an unseen-task claim.

```bash
for i in 2 3
do
  python -m benchmark run "${agent[@]}" --all --workers 4 --out "$work/full-$i" || break
  python -m benchmark replay "$work/full-$i/result.json" --require-all --verify \
    --html "$work/full-$i.html" --json > "$work/summary-$i.json" || break
done
```

## 6. Read the scorecard

1. **Coverage.** Report resolved / assigned. An unresolved Interactions forecast is excluded for both researchers from the success denominator and paired comparison. The model gain still counts. Incomplete runs are a separate issue.
2. **Success.** Divide Candidate's successes by resolved tasks. Check each suite and family. Families are dense networks, generative retrieval, sets, small language models, tabular, temporal and vision.
3. **Paired difference.** A win is Candidate succeeding where Ada fails. A loss is the reverse. A tie includes both successes and shared failures. The gain in percentage points is `100 × (wins − losses) / resolved`.
4. **Model gains.** Confirmed means clearing the applicable practical gain and quality gates. Supported additionally clears the paired 95% interval criterion. These describe the selected model. Diagnosis and Interactions separately score reasoning commitments.
5. **Hard Discovery.** Count confirmed improvements and report mean points over all assigned Discovery tasks. To confirm, the design must clear the validation and both test thresholds, win at least two of three refits per workload and avoid severe regression. The thresholds are a 3% relative reduction in loss or RMSE, or 0.005 absolute NDCG improvement. Points use the weaker workload. Keeping the incumbent earns zero. A severe regression earns −100.
6. **Uncertainty.** The two-sided exact sign test uses wins and losses, excluding ties. A `null` p-value means the researchers agreed on every resolved outcome. Interpret these unadjusted tests as descriptive. Related tasks can violate independence. Report each draw separately. For a pooled interval, aggregate repeated outcomes per task and resample tasks or related task groups together. Never count training seeds as separate research decisions.
7. **Efficiency.** Report invalid edits over attempted edits, model calls, tokens, wall time and costs. Read cost from your own logs. Ada is a script with no LLM inference cost.

### Why can a gain be confirmed without interval support?

![Three paired refits reduce test loss by 0.139, 0.062 and 0.143. The mean clears the threshold but the lower end of the confidence interval falls below it.](figures/paired-gains.svg)

In a [separate reference experiment](quickstart.md#lock-the-choice-and-read-the-result), all three paired refits improved test loss. The mean reduction was 0.115, clearing the practical threshold of about 0.005. The 95% interval ran from 0.001 to 0.228. Its lower bound fell short of the threshold. The evaluator recorded **confirmed = true** and **supported = false**.

That interval concerns one model change across training seeds. The paired sign test concerns the difference between researchers across tasks. A supported change on one task cannot tell you which researcher performs better overall.

### Compare your agent with Ada

The JSON summary exposes `overall.agents.Candidate`, `overall.comparisons["Candidate vs Ada"]`, `suite` and `family`. The HTML viewer lets you filter to **Researchers differ** and inspect designs, trial scores and held-out means. Also inspect shared failures, which that filter hides.

From the same shell, print coverage, wins/ties/losses and the success-rate change for each draw. Use this only for summaries from a Candidate vs Ada run.

```bash
python - "$work"/summary-*.json <<'PYTHON'
from pathlib import Path
import json, sys
for file in sys.argv[1:]:
    report = json.loads(Path(file).read_text())
    print(file)
    for section, rows in [('total', {'all': report['overall']}), ('suite', report['suite']), ('family', report['family'])]:
        for label, group in rows.items():
            pair = group['comparisons']['Candidate vs Ada']
            resolved = group['resolved']
            delta = pair['delta_pp']
            lift = 'unresolved' if delta is None else f'{delta:+.2f} pp'
            wtl = '/'.join(str(pair[k]) for k in ['wins','ties','losses'])
            print(f"{section:6} {label:14} {resolved:3}/{group['assigned']:<3} {wtl:12} {lift}")
PYTHON
```

## 7. Use failures to choose the next experiment

| Observed pattern | Next check |
|---|---|
| Many model gains but low Diagnosis success | Inspect the cause prediction and chosen repair separately. Check if the correct adapter was tried but lost validation selection. |
| Good Search, weak Transfer | Look for validation gains that disappear on shifted data. Check reliance on unstable features. |
| Weak Plateau | Read the four supplied trials. Check whether the agent repeats a failed mechanism or tests a genuinely different hypothesis. |
| Similar Discovery win counts but worse points | Inspect the weaker pack and severe regressions. A few large losses can outweigh many small wins. |
| Good models, weak Interactions | Compare pre-edit predictions against the four measured combinations. Inspect whether the agent predicts synergy whenever both edits help. |
| High invalid count | Check duplicate proposals, missing choice keys, shapes, size and runtime before spending more inference. |

Keep changes motivated by these observations in a new agent version. Freeze it before another independent evaluation. If the intervention is memory, compare memory off, always on and plateau-only with the same underlying model and inference allowance. Keep separate ledgers and prevent target history or future test evidence from leaking.

## 8. Report the result

> On **[resolved] of [assigned]** tasks with a scored outcome, **[agent]** solved **[n]** and Ada solved **[m]**. The paired difference was **[Δ] percentage points**, with **[wins] wins, [ties] ties and [losses] losses**. Across **[draws]** rounds, the largest gain was on **[suite]** and the largest regression was on **[suite]**. We used **[edits]** edits and **[inference cost]** per round. We tuned on **[development tasks]** and used **[isolation and memory policy]**.

Use the [submission template](../.github/ISSUE_TEMPLATE/result.md). Report each draw, revision, development overlap, controls, edit and inference budgets, coverage, gain sizes, paired comparisons, costs, failures and evaluation conditions. Share the reviewed `result.json` and its recorded digest. Retain the evaluator directory privately. Verification recalculates labels from stored measurements and cannot establish what the agent saw.

The [leaderboard](../LEADERBOARD.md) provides context. In the published round, Hybrid led Ada 138 to 136 across 239 resolved tasks. Its five wins, 231 ties and three losses imply +0.84 percentage points with a two-sided sign-test p-value of 0.727. That draw provides little evidence of a reliable advantage.

Keep the 56 Heuristic Learning targets, 24 Ranking Tradeoffs, 12 Harness Optimization tasks and 178 Research Proposals separate from the 240-task architecture score. Use those extensions only for capabilities your agent actually supports.

For an optional external check, [compare the original and improved agents on MLE-bench Lite](../integrations/mlebench/README.md). Freeze both versions before running the competitions. Report the change in medal rate separately and disclose any overlap with development tasks.

## Worked example from the trusted adapter

The evaluator ran the unchanged [example researcher](../examples/researcher.py) as Candidate against Ada. Both are Python scripts. This 12-task round took about 2 min 17 s with four CPU workers.

| Measure | Ada | Example Candidate |
|---|---:|---:|
| Successes | 8 / 12 | 6 / 12 |
| Confirmed architecture gains | 9 | 9 |
| Interval-supported gains | 7 | 6 |
| Mean Discovery points | 3.59 | 3.59 |
| Invalid edits | 0 | 0 |

Candidate had zero wins, ten ties and two losses. The difference was −16.67 percentage points with a two-sided sign-test p-value of 0.50. Only two tasks separated these scripts. Use that observation to design the next experiment. It gives little evidence about their relative performance over the full catalog.

Replay the [recorded result](../benchmark/autoresearch/results/paired-example-agent.json) from the repository root to verify the labels and generate the viewer without retraining. Use the explicit path here. `replay --sample` loads a separate round with Ada, Bo and Hybrid.

If you skipped [installation](#2-install-and-inspect-the-benchmark), omit `--verify` to view the stored scores with Python 3.12 or newer. With the CPU dependencies installed, `--verify` also recalculates the labels from the measurements.

```bash
python -m benchmark replay benchmark/autoresearch/results/paired-example-agent.json --verify \
  --sha256 cf1ee8a02d47b9035e73babf760ed074a7451e6e5bd101dd3b15d3db29e43661 \
  --html "${work:-.}/example.html"
```

Open `example.html` in the study directory (or the current directory if you skipped setup) and set **Outcomes** to **Researchers differ**. Keep the following evaluation outcomes out of the agent's context.

- On `diagnosis.dnn.probe-244f47`, both scripts selected the same repair. Ada found it at trial 2 and Candidate at trial 8. Both reduced held-out RMSE from 1.1854 to 0.4561. Candidate had already committed to a different cause. A useful next experiment would replace its first-option rule with a prediction based on the supplied activations and gradients.
- On `interactions.dnn.playbook-scale`, both selected the joint model. Candidate predicted additivity. Both test workloads supported antagonism, which Ada had predicted. Test a forecast policy that estimates whether the interventions address the same bottleneck.

Both losses were in dense networks. This points to two specific pre-edit decisions worth investigating. With only three dense-network tasks in this pilot, it does not establish a general weakness in that architecture family.
