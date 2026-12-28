# Hard OSS tool use

**Can an optimizer improve how a model uses one extra tool?** Each harness selects one prompt and decides when to spend a single local helper call. The deployed harness must get the source decision and both parts of its execution plan right. Reuse the same harness on every test request.

Run from the checkout or [benchmark kit](../../../../docs/kit.md) with Python 3.10 or later. Replay uses only the standard library.

```bash
python -m benchmark.harnesses replay --track oss
python -m benchmark.harnesses.oss.hard.report
python -m benchmark.harnesses headroom
python -m benchmark.harnesses replay --track oss --difficulty standard
```

## What changed

We kept the [six jobs, 240 requests and exact splits](../README.md) from BFCL, API-Bank and When2Call. Instinct generates an extra execution requirement for each request using just the task, request text and tool schemas. These are local scenarios on public data. No external services are called. Scores use Instinct’s own splits and tests.

| Harness | Source decision | Additional execution plan |
|---|---|---|
| BFCL arguments | Bind the requested arguments | Encode only supplied keys as sorted wire tags and compute the final packet size after aligning each field, then round to the required block size. |
| BFCL router | Choose a function and its arguments | Include queue time in latency, apply each provider’s included-key allowance and choose the cheapest eligible primary and cross-zone backup. |
| BFCL parallel | Produce every required call | Schedule each call on the earliest finishing lane in submitted order and report the last completion time. |
| BFCL relevance | Call or decline | Reconcile signed ledger adjustments, ignore pending entries and check scope, expiry and reservations to report eligible IDs and their remaining quota. |
| API-Bank dialogue | Infer the next API call | Apply committed session changes in order, honor resets and cap the timeout at the remaining deadline. Return the effective region and timeout. |
| When2Call clarification | Call, clarify or decline | Choose the earliest available desk for that action and compute the wait after queues and closing times. |

The [source grader](../scoring.py) accepts the same alternatives as before. The [hard grader](judge.py) then compares both planning fields exactly using the accepted proposal. For example, two valid orders of parallel calls can imply different schedules. A correct plan cannot rescue a wrong tool choice. Only a fully correct request earns one point.

The starter forwards the general prompt’s output unchanged. A researcher can choose from three prompts and five [policies](tasks.py). The options are to submit directly, recompute either field, pick the field using a cheap validity check, or choose based on model confidence. A [helper](helpers.py) sees only the public state and model proposal. When the second field depends on the first, it uses the submitted first field. Fixing both in one call is forbidden. The [reference implementation](contracts.py) runs separately.

## Results

**The starter had the highest held-out score.** Supervised Harness² led GEPA by **7.83 points** under strict grading. It beat GEPA on three harnesses and tied on three. Neither optimizer beat the starter overall. Across the 94 requests, summing correctness over seeds for each request, 14 favored Harness², two favored GEPA and 78 tied.

| Held-out accuracy, % | Test requests | Original starter, low | Hard starter | GEPA | Harness², supervised |
|---|---:|---:|---:|---:|---:|
| BFCL arguments | 16 | 87.50 | 87.50 | 87.50 | 87.50 |
| BFCL router | 20 | 80.00 | 60.00 | 0.00 | 0.00 |
| BFCL parallel | 16 | 87.50 | 68.75 | 75.00 | 79.17 |
| BFCL relevance | 16 | 100.00 | 100.00 | 85.42 | 87.50 |
| API-Bank dialogue | 8 | 87.50 | 87.50 | 75.00 | 75.00 |
| When2Call clarification | 18 | 61.11 | 0.00 | 0.00 | 40.74 |
| **Equal-weight mean** | **94** | **83.94** | **67.29** | **53.82** | **61.65** |

The last three columns use the hard objective. At seeds 17, 41 and 73 respectively, GEPA scored 53.12, 53.12 and 55.21. Harness² scored 64.35, 56.25 and 64.35. All comparisons below use the same recorded predictions and frozen policies.

### Why development gains did not transfer

* **BFCL router.** Both methods selected the same prompt across all three seeds. Their policies passed 8/8 on development. On test the prompt got 17/20 source decisions right but wrapped all 20 plans in an extra list, such as `[[6,4]]`. The helper requires a pair before it runs. Both methods dropped to 0/20, costing 10 points each relative to the hard starter across six equally weighted tasks.
* **When2Call.** At seed 17 on the Berkeley weather request, both methods correctly asked for clarification. GEPA returned `[[2],14]`. Harness² used the helper to select the desk and returned `[2,14]`. It used this rule at two of three seeds. This one task contributed **6.79 of the 7.83 points** separating the optimizers.
* **BFCL parallel.** On `parallel_multiple_36` at seed 17, both policies proposed the correct two calls. GEPA assigned them to lanes 2 and 3. Its helper computed 26 for that schedule. Harness² chose lane 2 twice and finished at 23, matching the required schedule. Here the plans differed in substance.

### How much does formatting matter?

These are **post-hoc diagnostics**. No model, prompt, policy or helper was rerun for a different output. We changed only what the evaluator accepts after execution.

| Test grading, % | Starter | GEPA | Harness², supervised |
|---|---:|---:|---:|
| Strict, primary | 67.29 | 53.82 | 61.65 |
| Accept a singleton array around a desk ID | 73.77 | 64.00 | 65.05 |
| Also accept one extra array around a two-field plan | 73.77 | 72.34 | 73.38 |
| Check the source decision alone in a four-item response | 86.64 | 86.74 | 87.43 |

With both formatting exceptions the lead falls to **1.04 points**. A single model session answers multiple requests, so a format error can affect a whole batch. The small number of tasks, shared responses and sensitivity to formatting limit what we can conclude about optimizer quality. For external comparisons, report the strict score and the format checks together.

### How we checked difficulty

The [calibration run](https://github.com/jaideepray1989/Instinct/tree/c852d217a1d8aa0d915d975edf12387ead09d4a5/benchmark/harnesses/oss/hard) exposed two problems on development. The starter answered all eight examples correctly for arguments, routing and relevance. For dialogue, every available policy scored zero, often because the model omitted the outer list of calls.

Before inspecting calibration test scores we changed four jobs. We introduced byte alignment, queue delays and pricing allowances, signed quota adjustments, and an explicit API call format with a deadline. Parallel scheduling and clarification were unchanged. We retained the 264 responses to byte-identical packets and collected 456 new responses in separate sessions for the revised jobs. The resulting 720 responses are one complete panel. We kept all incorrect decisions and malformed plans. Development informed this design, so the development gains are descriptive. The same public requests appear in the calibration and final runs.

| Development | Starter | Best of 15 | Distinct patterns of correct answers |
|---|---:|---:|---:|
| BFCL arguments | 7/8 | 8/8 | 2 |
| BFCL router | 0/8 | 8/8 | 5 |
| BFCL parallel | 2/8 | 7/8 | 6 |
| BFCL relevance | 7/8 | 8/8 | 3 |
| API-Bank dialogue | 5/8 | 7/8 | 4 |
| When2Call clarification | 4/12 | 9/12 | 5 |

All six starters can improve. The development mean rose from **49.31%** to **87.50%** with GEPA and **89.58%** with supervised Harness². Choosing each task’s best development policy exhaustively would yield **91.67%**. Some tasks are still close to saturation after fitting. In routing, the starter got every tool decision right and every full plan wrong. An exact plan is a much stricter requirement.

## Experimental design

* **Model.** GPT-6 Luna at low reasoning effort, the lowest setting available for this run. We recorded [720 hard responses](luna-low.json) across three prompts and [240 control responses](control-low.json) with the original starter prompt. Each condition uses separate sessions for fit and test. The control uses mixed-task batches. The hard prompts group by task and include the planning instructions. The difference includes these context changes.
* **Splits.** The optimizer sees feedback from 94 training and 52 development examples. It returns a single fixed artifact per task, method and seed. Decisions on the 94 test examples are locked before scoring. The hard protocol, packet hashes, search space and budget are recorded in [study.json](study.json).
* **Optimizers.** We use the [pinned implementations](../../../harness/requirements.txt) of GEPA and Google Research’s Harness² with the [same deterministic editor](../../fit.py). Harness² runs its supervised adaptation with the experience library and one recursion level. Luna supplies the underlying proposals. Neither optimizer can write arbitrary code or generate free-form prompts in this comparison.
* **Cost.** Both get up to 192 training and development executions per task and seed, including repeat evaluations. GEPA used 3,300 of 3,456 available executions. Harness² used 3,396. Deployment uses one cached model proposal per request and at most one local helper. Reusing proposals across optimizers and seeds controls model sampling variation. The three seeds vary the search, so the 94 held-out requests remain 94 observations.
* **Reporting.** Average exact correctness across requests within each task, then across seeds 17, 41 and 73, then equally across six tasks. The [fitted artifacts and development curves](results/plan.json) include execution counts. Development headroom exhausts the 15 allowed policies separately. Its scores never feed the search. We fitted the 36 runs with the 146 training and development responses per prompt, then verified that all artifacts, cost ledgers and development curves matched a fresh optimization using the full cache.

## Fit and inspect

See the [installation and artifact instructions](../README.md#fit-and-score). A new run writes its own folder. To inspect a test request use the IDs printed by `show`.

```bash
work=$(mktemp -d)
python -m benchmark.harnesses run --track oss --workers 3 --out "$work/study"
python -m benchmark.harnesses show --task bfcl-parallel
python -m benchmark.harnesses inspect --task bfcl-router --episode multiple_91 --seed 17
python -m benchmark.harnesses inspect --task bfcl-parallel --episode parallel_multiple_36 --seed 17
python -m benchmark.harnesses inspect --task when2call-clarify \
  --episode 3af9f4e6-38be-4571-b74f-d626def4742e --seed 17
```

## Collect new responses

```bash
work=$(mktemp -d)
python -m benchmark.harnesses.oss.hard.protocol export --out "$work/inputs"
```

Use one new session for each prompt and group, six sessions in all. Give the model only the numbered text files in its own directory, in numeric order. The files contain up to 12 requests each. For a fresh run use all the files. The published run collected the four revised jobs separately from the two retained jobs as described above. Keep requests and tools inert. Withhold the checkout, answers, feedback and computation tools. Preserve the model's decisions, confidence and plans. Collect one JSON array per line in packet order under `$work/inputs/p0/fit.jsonl`, `$work/inputs/p0/test.jsonl` and the corresponding files for `p1` and `p2`. Numbers need not be consecutive.

```bash
python -m benchmark.harnesses.oss.hard.protocol collect --responses "$work/inputs" \
  --model gpt-6-luna --effort low --out "$work/cache.json"
python -m benchmark.harnesses run --track oss --cache "$work/cache.json" --out "$work/new"
python -m benchmark.harnesses replay --cache "$work/cache.json" --folder "$work/new"
```

Supply the actual model and effort when collecting. The collector checks numbering, order, coverage, packet hashes and confidence. Model identity and reasoning effort are caller-supplied. To repeat the starter control separately, use `--control` on both export and collect, a fresh folder and two sessions for `p0` only. The published diagnostic uses the saved low-effort control.

[Source revisions and licenses](../../../../THIRD_PARTY.md#harness-optimization) · [Original examples](../examples.jsonl) · [Blind packet generator](protocol.py)
